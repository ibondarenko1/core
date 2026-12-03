#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
extern void *__libc_malloc(size_t);
static uint64_t *counter;
__attribute__((constructor)) static void start(void) {
  const char *path = getenv("MALLOC_COUNT_FILE");
  if (!path) return;
  int fd = open(path, O_RDWR);
  if (fd < 0) _exit(119);
  void *addr = mmap(NULL, 8, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (addr == MAP_FAILED) _exit(120);
  __atomic_store_n(&counter, addr, __ATOMIC_RELEASE);
}
void *malloc(size_t n) {
  void *p = __libc_malloc(n);
  uint64_t *c = __atomic_load_n(&counter, __ATOMIC_ACQUIRE);
  if (c && p) __atomic_fetch_add(c, 1, __ATOMIC_RELAXED);
  return p;
}
