/* Symbols libldpc.so references from the rest of OAI (logging, tracer,
 * thread pool, CRC). LDPCdecoder() itself does not use them. */
#include <stdlib.h>
#include <stdio.h>
static void die(const char *f) { fprintf(stderr, "stub %s called\n", f); abort(); }
int check_crc(void) { die("check_crc"); return 0; }
void completed_many_task_ans(void) { die("completed_many_task_ans"); }
void init_task_ans(void) { die("init_task_ans"); }
void join_task_ans(void) { die("join_task_ans"); }
void pushTpool(void) { die("pushTpool"); }
void logRecord_mt(void) { }
void insert_in_time_hist(void) { }
int cpu_meas_enabled;
char g_log_storage[1 << 16];
void *g_log = g_log_storage;
int T_active[4096];
char T_cache_storage[1 << 16];
void *T_cache = T_cache_storage;
volatile int T_freelist_head;
int T_stdout = 1;
