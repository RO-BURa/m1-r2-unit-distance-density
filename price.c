// price.c -- brute-force pricing for the pattern LP of Erdős #188 (patterns as columns).
// Enumerates all admissible red patterns S of a window (no red unit pair; every k-AP of the window has a red point) by DFS in
// index order and evaluates   w(S) = u0 + sum_{a in S} upt[a] + sum_{a<b in S} upair[a][b] + sum_{a<b<c in S} utri[c][a][b].
// Returns the patterns of largest weight above a threshold.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
static int n; static u64 adj[64]; static int nby[64]; static const u64 *by[64];
static const double *upt,*upair,*utri; static double thr; static int K,cap,cnt; static u64 *bm; static double *bw; static long long npat;
static int red[64];
static int cmpd(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x<y)-(x>y); }
static void shrink(void){
    // keep the K largest
    double *tmp=(double*)malloc(sizeof(double)*cnt); memcpy(tmp,bw,sizeof(double)*cnt); qsort(tmp,cnt,sizeof(double),cmpd); double cut=tmp[K-1]; free(tmp);
    int m=0; for(int i=0;i<cnt;i++) if(bw[i]>cut){ bw[m]=bw[i]; bm[m]=bm[i]; m++; }
    for(int i=m;i<cnt && m<K;i++) if(bw[i]==cut){ double w=bw[i]; u64 s=bm[i]; bw[m]=w; bm[m]=s; m++; }
    cnt=m; if(cut>thr) thr=cut;
}
static void rec(int i,u64 S,double w,int nr){
    if(i==n){ npat++; if(w>thr){ bw[cnt]=w; bm[cnt]=S; cnt++; if(cnt==cap) shrink(); } return; }
    int ok=1; for(int t=0;t<nby[i];t++) if(!(S&by[i][t])){ ok=0; break; }
    if(ok) rec(i+1,S,w,nr);
    if(!(S&adj[i])){
        double d=upt[i]; const double *Ti=utri+(size_t)i*n*n; const double *Pi=upair+(size_t)i*n;
        for(int x=0;x<nr;x++){ int b=red[x]; d+=Pi[b]; const double *Tb=Ti+(size_t)b*n; for(int y=x+1;y<nr;y++) d+=Tb[red[y]]; }
        red[nr]=i; rec(i+1,S|((u64)1<<i),w+d,nr+1);
    }
}
// byflat: concatenation of the AP masks grouped by their largest index; nby_[i] = number of masks with largest index i
long long price(int n_,const u64*adj_,const int*nby_,const u64*byflat,double u0,const double*upt_,const double*upair_,const double*utri_,double thr_,int K_,u64*outm,double*outw,int*nout){
    n=n_; const u64*p=byflat; for(int i=0;i<n;i++){ adj[i]=adj_[i]; nby[i]=nby_[i]; by[i]=p; p+=nby_[i]; }
    upt=upt_; upair=upair_; utri=utri_; thr=thr_; K=K_; cap=4*K_+16; cnt=0; npat=0;
    bm=(u64*)malloc(sizeof(u64)*cap); bw=(double*)malloc(sizeof(double)*cap);
    rec(0,0,u0,0);
    if(cnt>K) shrink();
    for(int i=0;i<cnt;i++){ outm[i]=bm[i]; outw[i]=bw[i]; } *nout=cnt; free(bm); free(bw); return npat;
}
// column assembly: for each mask, the list of row indices (norm row, point rows, pair rows, triple rows); returns total nnz
long long build_cols(int n_,int m,const u64*masks,int rnorm,const int*rpt,const int*rpair,const int*rtri,long long*starts,int*idx,long long maxnz){
    long long nz=0; int rd[64];
    for(int j=0;j<m;j++){
        starts[j]=nz; u64 S=masks[j]; int nr=0; for(int i=0;i<n_;i++) if((S>>i)&1) rd[nr++]=i;
        if(nz+1+nr+(long long)nr*nr+(long long)nr*nr*nr/6>maxnz) return -1;
        idx[nz++]=rnorm;
        for(int x=0;x<nr;x++) idx[nz++]=rpt[rd[x]];
        for(int x=0;x<nr;x++) for(int y=x+1;y<nr;y++){ int r=rpair[rd[x]*n_+rd[y]]; if(r>=0) idx[nz++]=r; }
        for(int x=0;x<nr;x++) for(int y=x+1;y<nr;y++) for(int z=y+1;z<nr;z++){ int r=rtri[((size_t)rd[z]*n_+rd[x])*n_+rd[y]]; if(r>=0) idx[nz++]=r; }
    }
    starts[m]=nz; return nz;
}

// ---------------------------------------------------------------- helpers for the interior point solver (unit-entry pattern columns)
#include <omp.h>
static int cmpi(const void*a,const void*b){ return (*(const int*)a)-(*(const int*)b); }
void sort_cols(long long ncol,const long long*starts,int*idx){
    #pragma omp parallel for schedule(dynamic,1024)
    for(long long j=0;j<ncol;j++) qsort(idx+starts[j],(size_t)(starts[j+1]-starts[j]),sizeof(int),cmpi);
}
// out[i] += sum_j x[j] [i in col j]
void col_axpy(int m,long long ncol,const long long*starts,const int*idx,const double*x,double*out){
    for(long long j=0;j<ncol;j++){ double v=x[j]; if(v==0.0) continue; for(long long a=starts[j];a<starts[j+1];a++) out[idx[a]]+=v; }
}
// out[j] = sum_{i in col j} y[i]
void col_dot(long long ncol,const long long*starts,const int*idx,const double*y,double*out){
    #pragma omp parallel for schedule(static)
    for(long long j=0;j<ncol;j++){ double v=0; for(long long a=starts[j];a<starts[j+1];a++) v+=y[idx[a]]; out[j]=v; }
}
// M (m x m, row-major, upper triangle incl. diagonal) += sum_j d[j] a_j a_j^T ; column indices must be sorted increasingly
void form_M(int m,long long ncol,const long long*starts,const int*idx,const double*d,double*M,const int*cut,int nthr){
    // cut[0..nthr]: row ranges handled by each thread
    #pragma omp parallel num_threads(nthr)
    {
        int t=omp_get_thread_num(); int lo=cut[t],hi=cut[t+1];
        for(long long j=0;j<ncol;j++){
            double dj=d[j]; if(dj==0.0) continue; long long s=starts[j],e=starts[j+1];
            for(long long a=s;a<e;a++){ int i1=idx[a]; if(i1<lo) continue; if(i1>=hi) break; double*row=M+(size_t)i1*m; for(long long b=a;b<e;b++) row[idx[b]]+=dj; }
        }
    }
}
// cost per row for load balancing: cost[i] = sum over columns containing i at position a of (len - a)
void row_cost(int m,long long ncol,const long long*starts,const int*idx,double*cost){
    for(long long j=0;j<ncol;j++){ long long s=starts[j],e=starts[j+1]; for(long long a=s;a<e;a++) cost[idx[a]]+=(double)(e-a); }
}

// ---------------------------------------------------------------- joint patterns of a window and an isometric copy
// compatible pairs (i,j): pattern i on the window, pattern j on the copy; forb[a] = mask of copy points at distance 1 from window point a;
// same[a] = index of the copy point coinciding with window point a (or -1).  Returns the number of pairs; fills I,J if non-NULL (up to cap).
long long compat_pairs(int n_,int nS,const u64*masks,const u64*forb,const int*same,int*I,int*J,long long cap){
    long long cnt=0;
    u64 smA=0,smB=0; for(int a=0;a<n_;a++) if(same[a]>=0){ smA|=(u64)1<<a; smB|=(u64)1<<same[a]; }
    for(int i=0;i<nS;i++){
        u64 S=masks[i],fb=0; for(int a=0;a<n_;a++) if((S>>a)&1) fb|=forb[a];
        u64 need=0; for(int a=0;a<n_;a++) if(same[a]>=0 && ((S>>a)&1)) need|=(u64)1<<same[a];
        for(int j=0;j<nS;j++){
            u64 T=masks[j]; if(T&fb) continue; if((T&smB)!=need) continue;
            if(I && cnt<cap){ I[cnt]=i; J[cnt]=j; } cnt++;
        }
    }
    return cnt;
}
// columns of the joint patterns: rows rowM1+i, rowM2+j, crow[a*n+b] (>=0) for a in S_i, b in S_j  (increasing order if crow is increasing in (a,b))
long long build_pair_cols(int n_,long long np,const int*I,const int*J,const u64*masks,int rowM1,int rowM2,const int*crow,long long*starts,int*idx,long long maxnz){
    long long nz=0; int ra[64],rb[64];
    for(long long q=0;q<np;q++){
        starts[q]=nz; u64 S=masks[I[q]],T=masks[J[q]]; int na=0,nb=0;
        for(int a=0;a<n_;a++){ if((S>>a)&1) ra[na++]=a; if((T>>a)&1) rb[nb++]=a; }
        if(nz+2+(long long)na*nb>maxnz) return -1;
        idx[nz++]=rowM1+I[q]; idx[nz++]=rowM2+J[q];
        for(int x=0;x<na;x++) for(int y=0;y<nb;y++){ int r=crow[ra[x]*n_+rb[y]]; if(r>=0) idx[nz++]=r; }
    }
    starts[np]=nz; return nz;
}

// ---------------------------------------------------------------- asymmetric coupling (base window A, copy of a sub-window B) and blocked normal equations
long long compat_pairs2(int nA,int nSA,int nSB,const u64*masksA,const u64*masksB,const u64*forb,const int*same,int*I,int*J,long long cap){
    long long cnt=0; u64 smB=0; for(int a=0;a<nA;a++) if(same[a]>=0) smB|=(u64)1<<same[a];
    for(int i=0;i<nSA;i++){
        u64 S=masksA[i],fb=0,need=0; for(int a=0;a<nA;a++) if((S>>a)&1){ fb|=forb[a]; if(same[a]>=0) need|=(u64)1<<same[a]; }
        for(int j=0;j<nSB;j++){ u64 T=masksB[j]; if(T&fb) continue; if((T&smB)!=need) continue; if(I && cnt<cap){ I[cnt]=i; J[cnt]=j; } cnt++; }
    }
    return cnt;
}
long long build_pair_cols2(int nA,int nB,long long np,const int*I,const int*J,const u64*masksA,const u64*masksB,int rowM1,int rowM2,const int*crow,long long*starts,int*idx,long long maxnz){
    long long nz=0; int ra[64],rb[64];
    for(long long q=0;q<np;q++){
        starts[q]=nz; u64 S=masksA[I[q]],T=masksB[J[q]]; int na=0,nb=0;
        for(int a=0;a<nA;a++) if((S>>a)&1) ra[na++]=a;
        for(int b=0;b<nB;b++) if((T>>b)&1) rb[nb++]=b;
        if(nz+2+(long long)na*nb>maxnz) return -1;
        idx[nz++]=rowM1+I[q]; idx[nz++]=rowM2+J[q];
        for(int x=0;x<na;x++) for(int y=0;y<nb;y++){ int r=crow[ra[x]*nB+rb[y]]; if(r>=0) idx[nz++]=r; }
    }
    starts[np]=nz; return nz;
}
// normal matrix in blocks: rows are split into D (each column has at most one D row; the D x D block is diagonal) and R.
// D1[k] += d_j ; B[k][r] += d_j ; MRR[r1][r2] += d_j (r1 <= r2 in R order; lower part also filled by symmetry at the end by the caller)
void form_M_blocked(long long ncol,const long long*starts,const int*idx,const double*d,const int*dpos,const int*rpos,int nD,int nR,double*D1,double*B,double*MRR,int nthr){
    #pragma omp parallel num_threads(nthr)
    {
        int t=omp_get_thread_num(); int lo=(int)((long long)nD*t/nthr),hi=(int)((long long)nD*(t+1)/nthr);
        double*loc=(double*)calloc((size_t)nR*nR,sizeof(double)); int rr[4096];
        for(long long j=0;j<ncol;j++){
            double dj=d[j]; if(dj==0.0) continue; long long s=starts[j],e=starts[j+1]; int k=-1,nr=0;
            for(long long a=s;a<e;a++){ int i=idx[a]; if(dpos[i]>=0) k=dpos[i]; else rr[nr++]=rpos[i]; }
            int mine = (k>=0) ? (k>=lo && k<hi) : (t==0);
            if(!mine) continue;
            if(k>=0){ D1[k]+=dj; double*row=B+(size_t)k*nR; for(int x=0;x<nr;x++) row[rr[x]]+=dj; }
            for(int x=0;x<nr;x++){ double*row=loc+(size_t)rr[x]*nR; for(int y=0;y<nr;y++) row[rr[y]]+=dj; }
        }
        #pragma omp critical
        { for(size_t q=0;q<(size_t)nR*nR;q++) MRR[q]+=loc[q]; }
        free(loc);
    }
}
