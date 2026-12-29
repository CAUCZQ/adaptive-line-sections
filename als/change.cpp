// Coupled change maps: integer endpoints and volume numerators for d <= 4.
#include "intmath.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <queue>
#include <cstring>
#include <numeric>
using namespace std;
using Z=int64_t;
using Q=__int128_t;
using U=UInt256;
const Z D=Z(1)<<58;
inline Q sq(Z t){return Q(t)*t;}
struct Ext { Z l[4]={},u[4]={}; };
struct Atom { Z x[4]; int g; };
struct Counts{
 int lo[3]={},hi[3]={};
 int label(int k,bool pair) const {
   if(lo[0]+lo[1]>=k&&hi[0]+hi[2]<k)return 1;
   if(hi[0]+hi[1]<k||lo[0]+lo[2]>=k||(pair&&hi[1]<=lo[2]))return 0;
   return -1;
 }
};
struct Node{
 Ext b;
 vector<int> ids;
 Counts c;
 int left=-1,axis=0,status=-1,first=0,end=0;
 U v=1;
};
struct Event{Z x;int g,sg;};
struct Mark{Z x;int axis,label;};
struct Cell{int i;Q mins[4],maxs[4],low,high;};
struct Mass{U l=0,u=0;};
struct Map{
  int d,k,P,root,mode; bool single; Q small,big;
  vector<Atom> atoms;vector<Node> tree;vector<Mark> bands;
  vector<Cell> cells;vector<Event> ev;
  priority_queue<pair<U,int>> queue;
  Mass totals[4];U den=0,predicted=0;
  uint64_t checks=0,ne=0;int leaves=0,core=0;
  inline void limits(const Ext& b,const Atom &a,int j,Q& r,Q& s)const{
     Z l=b.l[j],u=b.u[j],x=a.x[j],da=abs(x-l),db=abs(x-u);
     bool circ=P&(1<<j);
     if(circ){ da=min(da,D-da);db=min(db,D-db); }
     r=(l<=x&&x<=u)?0:sq(min(da,db));s=sq(max(da,db));
     if(circ){Z opp=(x+D/2)%D;
        if(l<=opp&&opp<=u)s=sq(D/2);
     }
  }
  int add(const Ext& b,const int* origin,const vector<int>& pool) {
     int id=(int)tree.size();
     tree.emplace_back();
     Node& w=tree.back();w.b=b;
     for(int j=0;j<d;j++){
       w.v*=uint64_t(b.u[j]-b.l[j]);
       if(b.u[j]-b.l[j]>b.u[w.axis]-b.l[w.axis])w.axis=j;
     }
     copy_n(origin,3,w.c.lo);copy_n(origin,3,w.c.hi);
     for(int i:pool){
       auto &a=atoms[i];Q mn=0,mx=0;
       checks++;
       for(int j=0;j<d;j++){
         Q r,s;limits(b,a,j,r,s);mn+=r;mx+=s;
         if(mn>big)break;
       }
       if(mn>big)continue;
       w.c.hi[a.g]++;
       if(mx<=small)w.c.lo[a.g]++;
       else w.ids.push_back(i);
     }
     // Keep the same subdivision for both filters. Switch the extra
     // inequality only when classifying open slabs in terminal boxes.
     w.status=w.c.label(k,false);
     if(w.status==-1)queue.push({w.v,-id});
     else vector<int>().swap(w.ids);
     return id;
  }
  void build(int budget){
    tree.reserve(budget);
    vector<int> full(atoms.size());iota(full.begin(),full.end(),0);
    int origin[3]={0,single?k:0,0};
    for(int i=0;i<root;i++){add(roots[i],origin,full);den+=tree[i].v;}
    while(!queue.empty()&&int(tree.size())+2<=budget){
      int i=-queue.top().second;queue.pop();
      Node& w=tree[i];w.left=tree.size();int j=w.axis;
      Ext a=w.b,b=a;Z mid=(a.l[j]+a.u[j])/2;
      assert(mid>a.l[j]&&mid<a.u[j]);
      a.u[j]=b.l[j]=mid;
      add(a,w.c.lo,w.ids);add(b,w.c.lo,w.ids);
      vector<int>().swap(w.ids);
    }
  }
  vector<Ext> roots;
  void prepare(const Node& w){
    cells.clear();
    for(int i:w.ids){
      Cell c{};c.i=i;
      for(int j=0;j<d;j++){
        limits(w.b,atoms[i],j,c.mins[j],c.maxs[j]);
        c.low+=c.mins[j];c.high+=c.maxs[j];
      }
      cells.push_back(c);
    }
  }
  void profile(const Node& w,int j){
    ev.clear();Z lo=w.b.l[j],hi=w.b.u[j];
    auto emit=[&](Z l,Z r,int g){
       l=max(l,lo);r=min(r,hi);
       if(l<r){ev.push_back({l,g,1});ev.push_back({r,g,-1});}
    };
    for(auto& c:cells){
      auto &a=atoms[c.i];Z x=a.x[j];bool circ=P&(1<<j);
      for(int kind=0;kind<2;kind++){
         Q s=kind?small-c.high+c.maxs[j]:big-c.low+c.mins[j];
         if(s<0)continue;
         Z h=isqroot(s);
         if(!kind&&sq(h)<s)++h;
         // Avoid losing a possible point at a zero-radius tangency.
         if(!kind && h==0)h=1;
         int g=a.g+kind*3;
         if(circ&&h>=D/2)emit(lo,hi,g);
         else {
            emit(x-h,x+h,g);
            if(circ&&x-h<=0)emit(x-h+D,x+h+D,g);
            if(circ&&x+h>=D)emit(x-h-D,x+h-D,g);
         }
      }
    }
    sort(ev.begin(),ev.end(),[](auto &a,auto &b){return a.x<b.x;});ne+=ev.size();
  }
  void terminal(Node& w){
     leaves++;
     const int start=mode==4?0:mode,stop=mode==4?4:mode+1;
     bool needs=false;
     for(int m=start;m<stop;m++){
       int c=w.c.label(k,m<2&&(m&1));
       if(c==1)totals[m].l+=w.v;
       if(c==1||(c==-1&&m<2))totals[m].u+=w.v;
       if(c==-1&&m>=2)needs=true;
     }
     if(!needs)return;
     core++;prepare(w);w.first=bands.size();
     U pass[2]={1,1},notyes[2]={1,1}; Z allowed[4]={},excluded[4]={};
     for(int j=0;j<d;j++){
       profile(w,j); Z pos=w.b.l[j],end=w.b.u[j];
       Z yes[2]={},no[2]={};
       Counts v;
       for(int g=0;g<3;g++)v.hi[g]=v.lo[g]=w.c.lo[g];
       size_t p=0;
       while(pos<end){
         while(p<ev.size()&&ev[p].x==pos){auto e=ev[p++]; if(e.g<3)v.hi[e.g]+=e.sg;else v.lo[e.g-3]+=e.sg;}
         Z h=p==ev.size()?end:ev[p].x;
         assert(h>pos);
         // A separate diagnostic pass sums newly rejected lengths.
         if(mode==4 && v.label(k,false)!=0){
            allowed[j]+=h-pos;
            if(v.hi[1]<=v.lo[2])excluded[j]+=h-pos;
         }
         for(int f=mode==4?0:mode-2;f< (mode==4?2:mode-1);f++){
            int z=v.label(k,f);
            if(z==1)yes[f]+=h-pos;
            if(z==0)no[f]+=h-pos;
            if(mode!=4){
               bands.push_back({h,j,z});
            }
         }
         pos=h;
       }
       for(int f=0;f<2;f++){
          Z len=end-w.b.l[j];pass[f]*=uint64_t(len-no[f]); notyes[f]*=uint64_t(len-yes[f]);
       }
     }
     w.end=bands.size();
     if(mode==4){
       // Telescope the independent product versus the product
       // after replacing one independent factor at a time.
       U gain=0;
       for(int j=0;j<d;j++){
          U x=1;
          for(int h=0;h<d;h++)
             x*=uint64_t(h<j?allowed[h]-excluded[h]:h==j?excluded[h]:allowed[h]);
          gain+=x;
       }
       assert(gain==pass[0]-pass[1]); predicted+=gain;
     }
     for(int m=max(start,2);m<stop;m++){
       if(w.c.label(k,false)!=-1)continue;
       U l=w.v-notyes[m-2],u=pass[m-2];assert(!(u<l));
       totals[m].l+=l;totals[m].u+=u;
     }
  }
  void run(int budget){
    build(budget);
    for(auto &w:tree)if(w.left<0)terminal(w);
  }
  int query(const double* q,bool verify)const{
    Z z[4]={};for(int j=0;j<d;j++)z[j]=Z(q[j]*D);
    int ix=0;
    if(root>1){
      for(;ix<root;ix++){
        bool ok=true;for(int j=0;j<d;j++)if(q[j]<ldexp((double)roots[ix].l[j],-58)||q[j]>ldexp((double)roots[ix].u[j],-58))ok=false;
        if(ok)break;
      }
      assert(ix<root);
    }
    while(tree[ix].left>=0){auto& b=tree[ix];int j=b.axis;ix=b.left+(z[j]>=(b.b.l[j]+b.b.u[j])/2);}
    auto& w=tree[ix];if(w.status!=-1)return w.status;
    int status=-1;
    for(int p=w.first;p<w.end;p++){
      auto& m=bands[p];int j=m.axis;
      Z a=(p==w.first||bands[p-1].axis!=j)?w.b.l[j]:bands[p-1].x;
      // Slab certificates are open. Exact boundary values can fall back.
      if(z[j]>a&&z[j]<m.x&&m.label>=0){
        assert(status<0||status==m.label);status=m.label;
      }
    }
    if(status!=-1||!verify)return status;
    Counts c;for(int h=0;h<3;h++)c.hi[h]=c.lo[h]=w.c.lo[h];
    Ext qbox;for(int j=0;j<d;j++)qbox.l[j]=qbox.u[j]=z[j];
    for(int i:w.ids){Q ds=0;auto &a=atoms[i];
       for(int j=0;j<d;j++){ Q r,s;limits(qbox,a,j,r,s);ds+=r; }
       if(ds<=small)c.lo[a.g]++;
       if(ds<=big)c.hi[a.g]++;
    }
    return c.label(k,true);
  }
};
extern "C" void *fit_change(int d,int k,int periodic,int n,const Z* positions,const int* classes,Z radius,int nb,const Z* roots,int budget,int mode,int single,uint64_t* out){
   auto z=new Map();z->d=d;z->k=k;z->P=periodic;z->root=nb;z->mode=mode;z->single=single;
   z->big=sq(radius+2*d+1);z->small=radius>=2*d?sq(radius-2*d):-1;
   for(int i=0;i<n;i++){Atom a{};a.g=classes[i];copy_n(positions+i*d,d,a.x);z->atoms.push_back(a);}
   for(int h=0;h<nb;h++){
     Ext b;copy_n(roots+2*h*d,d,b.l);copy_n(roots+2*h*d+d,d,b.u);z->roots.push_back(b);
   }
   z->run(budget);
   memcpy(out,&z->den,32);
   for(int m=0;m<4;m++){memcpy(out+4+8*m,&z->totals[m].l,32);memcpy(out+8+8*m,&z->totals[m].u,32);}
   out[36]=z->tree.size();out[37]=z->leaves;out[38]=z->core;out[39]=z->checks;out[40]=z->ne;out[41]=z->bands.size();
   size_t bytes=z->tree.capacity()*sizeof(Node)+z->atoms.capacity()*sizeof(Atom)+z->bands.capacity()*sizeof(Mark);
   for(auto& w:z->tree)bytes+=sizeof(int)*w.ids.capacity();
   out[42]=bytes;
   memcpy(out+43,&z->predicted,32);
   // Count stored numeric fields and candidate IDs, no allocator slack.
   size_t payload=sizeof(Map)+z->tree.size()*sizeof(Node)+z->atoms.size()*sizeof(Atom)
       +z->bands.size()*sizeof(Mark)+z->roots.size()*sizeof(Ext);
   for(auto& w:z->tree)payload+=sizeof(int)*w.ids.size();
   out[47]=payload;
   // Clear temporary scratch structures and release queue buffers.
   std::vector<Event>().swap(z->ev);std::vector<Cell>().swap(z->cells);
   decltype(z->queue) empty;
   empty.swap(z->queue);
   out[48]=bytes+sizeof(Map)+z->roots.capacity()*sizeof(Ext);
   return z;
}
extern "C" void query_change(Map* m,int n,const double* q,int back,signed char* out){
   for(int i=0;i<n;i++)out[i]=m->query(q+i*m->d,back);
}
extern "C" void free_change(Map* m){delete m;}
