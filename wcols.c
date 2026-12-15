// wcols.c -- weighted sparse pattern columns for the interior point solver (orbit-reduced LPs)
#include <omp.h>
#include <stdlib.h>
long long aggregate(long long ncol,const long long*starts,const int*idx,long long*nstarts,int*nidx,float*nval){
    long long nz=0;
    for(long long j=0;j<ncol;j++){ nstarts[j]=nz; long long a=starts[j],e=starts[j+1];
        while(a<e){ int i=idx[a]; long long b=a; while(b<e&&idx[b]==i) b++; nidx[nz]=i; nval[nz]=(float)(b-a); nz++; a=b; } }
    nstarts[ncol]=nz; return nz;
}
void wcol_axpy(int m,long long ncol,const long long*starts,const int*idx,const float*val,const double*x,double*out){
    for(long long j=0;j<ncol;j++){ double v=x[j]; if(v==0.0) continue; for(long long a=starts[j];a<starts[j+1];a++) out[idx[a]]+=v*val[a]; }
}
void wcol_dot(long long ncol,const long long*starts,const int*idx,const float*val,const double*y,double*out){
    #pragma omp parallel for schedule(static)
    for(long long j=0;j<ncol;j++){ double v=0; for(long long a=starts[j];a<starts[j+1];a++) v+=y[idx[a]]*val[a]; out[j]=v; }
}
void wform_M(int m,long long ncol,const long long*starts,const int*idx,const float*val,const double*d,double*M,const int*cut,int nthr){
    #pragma omp parallel num_threads(nthr)
    {
        int t=omp_get_thread_num(); int lo=cut[t],hi=cut[t+1];
        for(long long j=0;j<ncol;j++){
            double dj=d[j]; if(dj==0.0) continue; long long s=starts[j],e=starts[j+1];
            for(long long a=s;a<e;a++){ int i1=idx[a]; if(i1<lo) continue; if(i1>=hi) break; double*row=M+(size_t)i1*m; double w=dj*val[a]; for(long long b=a;b<e;b++) row[idx[b]]+=w*val[b]; }
        }
    }
}
// index lists of patterns with rows for points, pairs, triples and quadruples (tables map sorted index tuples to row numbers, -1 = no row)
typedef unsigned long long u64;
long long build_cols4(int n_,int m,const u64*masks,int rnorm,const int*rpt,const int*rpair,const int*rtri,const int*rquad,long long*starts,int*idx,long long maxnz){
    long long nz=0; int rd[64]; size_t n=n_;
    for(int j=0;j<m;j++){
        starts[j]=nz; u64 S=masks[j]; int nr=0; for(int i=0;i<n_;i++) if((S>>i)&1) rd[nr++]=i;
        long long need=1+nr+(long long)nr*nr+(long long)nr*nr*nr/6+(long long)nr*nr*nr*nr/24+8; if(nz+need>maxnz) return -1;
        idx[nz++]=rnorm;
        for(int x=0;x<nr;x++) idx[nz++]=rpt[rd[x]];
        for(int x=0;x<nr;x++) for(int y=x+1;y<nr;y++){ int r=rpair[rd[x]*n_+rd[y]]; if(r>=0) idx[nz++]=r; }
        if(rtri) for(int x=0;x<nr;x++) for(int y=x+1;y<nr;y++) for(int z=y+1;z<nr;z++){ int r=rtri[((size_t)rd[z]*n+rd[x])*n+rd[y]]; if(r>=0) idx[nz++]=r; }
        if(rquad) for(int x=0;x<nr;x++) for(int y=x+1;y<nr;y++) for(int z=y+1;z<nr;z++) for(int w=z+1;w<nr;w++){ int r=rquad[(((size_t)rd[x]*n+rd[y])*n+rd[z])*n+rd[w]]; if(r>=0) idx[nz++]=r; }
    }
    starts[m]=nz; return nz;
}
