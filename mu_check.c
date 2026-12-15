/* mu_check.c -- independent check of step (1): for one window, the exact maximum over all independent sets S of Psi(S) = sum_{T subset S} g(T).
   Input (text, produced by dump_window.py from the certificate):  n   then n adjacency masks (hex)   then m   then m lines  "mask(hex) coefficient(decimal)".
   Method: depth-first enumeration of all independent sets, vertices added in increasing order; the terms are grouped by their largest element.
   Arithmetic: __int128 (no overflow for |g| < 2^62 and fewer than 2^60 terms).   Output: number of independent sets and the maximum. */
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64; typedef __int128 i128;
static int n; static u64 adj[64]; static long nt[64]; static u64 *tm[64]; static long long *tg[64];
static unsigned long long count=0; static i128 best=0;
static void rec(int v0,u64 S,u64 forb,i128 psi){
    count++; if(psi>best) best=psi;
    for(int v=v0;v<n;v++){
        if((forb>>v)&1ULL) continue;
        i128 add=0; const u64 *m=tm[v]; const long long *g=tg[v]; u64 notS=~S;
        for(long i=0;i<nt[v];i++) if(!(m[i]&notS)) add+=g[i];
        rec(v+1,S|(1ULL<<v),forb|adj[v],psi+add);
    }
}
int main(int argc,char**argv){
    FILE*f=fopen(argv[1],"r"); if(!f) return 2; long m;
    if(fscanf(f,"%d",&n)!=1||n>63) return 2;
    for(int i=0;i<n;i++) if(fscanf(f,"%llx",&adj[i])!=1) return 2;
    if(fscanf(f,"%ld",&m)!=1) return 2;
    u64*M=malloc(sizeof(u64)*(m+1)); long long*G=malloc(sizeof(long long)*(m+1)); int*top=malloc(sizeof(int)*(m+1));
    for(long i=0;i<m;i++){ if(fscanf(f,"%llx %lld",&M[i],&G[i])!=2) return 2; int t=63; while(!((M[i]>>t)&1ULL)) t--; top[i]=t; nt[t]++; }
    for(int v=0;v<n;v++){ tm[v]=malloc(sizeof(u64)*(nt[v]+1)); tg[v]=malloc(sizeof(long long)*(nt[v]+1)); nt[v]=0; }
    for(long i=0;i<m;i++){ int t=top[i]; tm[t][nt[t]]=M[i]&~(1ULL<<t); tg[t][nt[t]]=G[i]; nt[t]++; }
    rec(0,0ULL,0ULL,0);
    /* print the 128-bit maximum in decimal */
    char buf[64]; int k=0; i128 b=best; if(b==0) buf[k++]='0'; while(b>0){ buf[k++]='0'+(int)(b%10); b/=10; }
    printf("independent sets: %llu   max Psi: ",count); while(k>0) putchar(buf[--k]); putchar('\n'); return 0;
}
