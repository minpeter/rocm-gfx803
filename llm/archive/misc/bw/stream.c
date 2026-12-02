#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <sys/mman.h>
// simple STREAM-like: copy & triad over 2 GiB arrays, report best GB/s
int main(int argc,char**argv){
  size_t n = (argc>1? atol(argv[1]):256)*1024*1024/8; // MiB -> doubles
  double *a=aligned_alloc(1<<21,n*8),*b=aligned_alloc(1<<21,n*8),*c=aligned_alloc(1<<21,n*8); if(getenv("THP")){madvise(a,n*8,MADV_HUGEPAGE);madvise(b,n*8,MADV_HUGEPAGE);madvise(c,n*8,MADV_HUGEPAGE);}
  #pragma omp parallel for
  for(size_t i=0;i<n;i++){a[i]=1;b[i]=2;c[i]=0;}
  double best_copy=0,best_triad=0,best_read=0;
  for(int r=0;r<8;r++){
    double t=omp_get_wtime();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) c[i]=a[i];
    t=omp_get_wtime()-t; double gb=2.0*n*8/t/1e9; if(gb>best_copy)best_copy=gb;
    t=omp_get_wtime();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) a[i]=b[i]+3.0*c[i];
    t=omp_get_wtime()-t; gb=3.0*n*8/t/1e9; if(gb>best_triad)best_triad=gb;
    double s=0; t=omp_get_wtime();
    #pragma omp parallel for reduction(+:s)
    for(size_t i=0;i<n;i++) s+=a[i];
    t=omp_get_wtime()-t; gb=1.0*n*8/t/1e9; if(gb>best_read)best_read=gb; if(s==12345)printf("x");
  }
  printf("threads=%d copy=%.1f triad=%.1f read=%.1f GB/s\n",omp_get_max_threads(),best_copy,best_triad,best_read);
}
