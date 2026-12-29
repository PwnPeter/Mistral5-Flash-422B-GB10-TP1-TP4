// For csrc/ml5_pager.c on a test machine, whose drive answers before anyone could be too early: now
// and then, a read takes long enough for everything else to overtake it.
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static atomic_int reject_direct, rejected;
void shim_reject_direct(int enabled) { reject_direct = enabled; rejected = 0; }
int shim_rejections(void) { return rejected; }

// Both read paths ask before a direct read: pread's readers and the io_uring rings.
static int shim_refuse_direct(int file) {
#ifdef O_DIRECT
  if (reject_direct && (fcntl(file, F_GETFL) & O_DIRECT)) {
    ++rejected;
    return 1;
  }
#endif
  (void)file;
  return 0;
}
#define ML5_REFUSE_DIRECT(fd) shim_refuse_direct(fd)

// What a container's seccomp profile (EPERM), an old kernel (ENOSYS) or a sysctl would answer io_uring_setup.
__attribute__((unused)) static int shim_uring_refused(void) {  // only builds with io_uring ask
  const char* errno_name = getenv("ML5_SHIM_URING_ERRNO");
  return errno_name ? atoi(errno_name) : 0;
}
#define ML5_URING_REFUSED() shim_uring_refused()

static ssize_t slow_pread(int file, void* to, size_t bytes, off_t offset) {
  static atomic_uint reads;
  if (shim_refuse_direct(file)) {
    errno = EFAULT;
    return -1;
  }
  if (atomic_fetch_add(&reads, 1) % 29 == 0) nanosleep(&(struct timespec){0, 20000000}, NULL);
  return pread(file, to, bytes, offset);
}
#define pread slow_pread
