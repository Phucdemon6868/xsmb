/* Position-pair "cau": two-digit number = digit[i] digit[j] of draw t-lag, checked in draw t. */
#include <stdlib.h>
#include <string.h>
#define P 107
#define R (P*P)
#define NUM(d,t,i,j) ((d)[(long)(t)*P+(i)]*10+(d)[(long)(t)*P+(j)])

/* hits per rule inside [a,b) */
void scan(const signed char*d,const unsigned char*occ,int lag,int a,int b,int*hits){
  memset(hits,0,R*sizeof(int));
  for(int t=a<lag?lag:a;t<b;t++){const unsigned char*o=occ+(long)t*100;
    for(int i=0;i<P;i++){int h=d[(long)(t-lag)*P+i]*10;const signed char*row=d+(long)(t-lag)*P;int*hh=hits+i*P;
      for(int j=0;j<P;j++)hh[j]+=o[h+row[j]];}}
}

/* Walk forward with lag 1. Before draw t every rule is ranked using draws < t only.
   out[0..2]: hits when betting the top-10 rules by current streak / last-30 / last-365 record (days in [a,b)).
   feat (T*100*3): per number, rules with streak>=3 producing it, their mean 30-draw record, longest streak.
   streak_end / h30_end: rule state after the last draw. */
void follow(const signed char*d,const unsigned char*occ,int T,int a,int b,long*out,float*feat,int*streak_end,int*h30_end){
  int*streak=calloc(R,4),*h30=calloc(R,4),*h365=calloc(R,4);
  unsigned char*hist=calloc((size_t)R*365,1);
  out[0]=out[1]=out[2]=0;
  for(int t=1;t<=T;t++){
    if(feat && t<=T){ float*f=feat+(long)t*300; float cnt[100]={0},rate[100]={0},mx[100]={0},all[100]={0};
      for(int r=0;r<R;r++){int n=NUM(d,t-1,r/P,r%P); all[n]+=1; rate[n]+=h30[r]; if(streak[r]>=3)cnt[n]+=1; if(streak[r]>mx[n])mx[n]=streak[r];}
      for(int n=0;n<100;n++){f[n*3]=cnt[n]/100.f; f[n*3+1]=all[n]>0?rate[n]/all[n]/30.f:0.2377f; f[n*3+2]=mx[n];} }
    if(t==T)break;
    if(t>=a&&t<b){ int*key[3]={streak,h30,h365};
      for(int m=0;m<3;m++){int best[10],bk[10];for(int k=0;k<10;k++){best[k]=-1;bk[k]=-1;}
        /* ties are broken by a day-dependent scramble so no position is favoured */
        for(int q=0;q<R;q++){int r=(int)(((long)q*7919+t*104729L)%R);int v=key[m][r];
          if(v>bk[9]){int k=9;while(k>0&&v>bk[k-1]){bk[k]=bk[k-1];best[k]=best[k-1];k--;}bk[k]=v;best[k]=r;}}
        for(int k=0;k<10;k++)out[m]+=occ[(long)t*100+NUM(d,t-1,best[k]/P,best[k]%P)];
      }
    }
    for(int r=0;r<R;r++){int h=occ[(long)t*100+NUM(d,t-1,r/P,r%P)];
      streak[r]=h?streak[r]+1:0;
      unsigned char*ring=hist+(size_t)r*365;
      int old365=t>365?ring[t%365]:0, old30=t>30?ring[(t-30)%365]:0;
      h365[r]+=h-old365; h30[r]+=h-old30; ring[t%365]=h;}
  }
  if(streak_end)memcpy(streak_end,streak,R*4);
  if(h30_end)memcpy(h30_end,h30,R*4);
  free(streak);free(h30);free(h365);free(hist);
}
