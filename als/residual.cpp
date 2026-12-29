// Inverse sampling on the union of products of possibly disconnected intervals.
// Input z is the frozen numeric map of methods/sections.cpp.
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
struct Axis {
  vector<double> start,len;
  double mass=0;
  void add(double a,double b){if(b>a){start.push_back(a);len.push_back(b-a);mass+=b-a;}}
  double draw(double u) const{
    double v=u*mass;
    for(size_t i=0;i<len.size();i++){
      if(v<len[i]||i+1==len.size()){
        double l=start[i],r=l+len[i];
        return max(nextafter(l,r),min(l+v,nextafter(r,l)));
      }
      v-=len[i];
    }
    return NAN;
  }
};
extern "C" double sample(const double* z,int d,const double* u,int n,double* q){
  vector<vector<Axis>> pieces;vector<double> weights;double total=0;
  const double* ids=z+6+12*int(z[5]);
  for(int i=0;i<int(z[4]);i++){
    auto b=z+int(ids[i]);auto p=b+2*d;
    if(p[0]>=0||p[3]<0)continue;
    vector<Axis> cell(d);
    for(int j=0;j<d;j++)cell[j].add(b[j],b[j+d]);
    int count=p[4];p+=5;
    for(int a=0;a<count;a++){
      int j=p[0],sz=p[1];p+=2;cell[j]=Axis();
      for(int l=0;l+1<sz;l++)if(p[3*l+2]>=2)cell[j].add(p[3*l],p[3*l+3]);
      p+=3*sz;
    }
    double volume=1;for(auto& v:cell)volume*=v.mass;
    if(volume>0){total+=volume;pieces.push_back(move(cell));weights.push_back(total);}
  }
  if(total==0)return 0;
  for(int t=0;t<n;t++,u+=d+1,q+=d){
    int ind=upper_bound(weights.begin(),weights.end(),total*u[0])-weights.begin();
    ind=min(ind,int(weights.size()-1));
    for(int j=0;j<d;j++)q[j]=pieces[ind][j].draw(u[j+1]);
  }
  return total;
}

// Conditional integration over each leaf's unresolved product, including disconnected axes.
#include <numeric>
#include <random>
#include <stdexcept>
struct Cell{
    vector<Axis> a;
    double wt=1,frac=0;
    int count=1;
    explicit Cell(int d):a(d){}
    void finish(){for(auto &q:a)wt*=q.mass;}
};
using Event=pair<double,int>;
double gap_segment(double l,double h,const vector<Event>& ev,int need){
    if(need<=0)return 0;
    double s=0,last=l;int count=0;
    for(auto e:ev){
        if(e.first>=h)break;
        if(e.first>last){if(count<need)s+=e.first-last;last=e.first;}
        count+=e.second;
    }
    if(count<need)s+=h-last;
    return s;
}
extern "C" double integrate_cells(const double* z,int type,int boxes,const double* x,int n,int d,
       const int* circ,int k,double r,const double* u,int m,int seed,int axis_mode,double *stats){
  try {
    vector<Cell> cs;
    if(type==0){
        const double* ids=z+6+12*int(z[5]);
        for(int i=0;i<int(z[4]);i++){
            auto b=z+int(ids[i]);auto p=b+2*d;
            if(p[0]>=0||p[3]<0)continue;
            Cell c(d);
            for(int j=0;j<d;j++)c.a[j].add(b[j],b[d+j]);
            int na=p[4];p+=5;
            for(int a=0;a<na;a++){
                int j=p[0],nc=p[1];p+=2;c.a[j]=Axis();
                for(int v=0;v+1<nc;v++)if(p[3*v+2]>=2)c.a[j].add(p[3*v],p[3*v+3]);
                p+=3*nc;
            }
            c.finish();if(c.wt>0)cs.push_back(move(c));
        }
    }else{
        for(int i=0;i<boxes;i++){
            Cell c(d);auto b=z+i*2*d;
            for(int j=0;j<d;j++)c.a[j].add(b[j],b[d+j]);
            c.finish();if(c.wt>0)cs.push_back(move(c));
        }
    }
    double W=0;for(auto& c:cs)W+=c.wt;
    stats[0]=W;stats[1]=cs.size();if(!cs.size())return 0;
    if(m<int(cs.size()))return -1;
    // Give each stratum at least one observation, distribute remainder by Hamilton rounding.
    int rest=m-int(cs.size()),left=m;vector<int> order(cs.size());iota(order.begin(),order.end(),0);
    for(auto& c:cs){
        double y=rest*c.wt/W;c.count+=int(y);left-=c.count;c.frac=y-int(y);
    }
    stable_sort(order.begin(),order.end(),[&](int i,int j){return cs[i].frac>cs[j].frac;});
    for(int a=0;a<left;a++)cs[order[a]].count++;
    double total=0,varupper=0;int used=0;const double pad=1e-12*(1+d+r*r);
    mt19937 gen(seed);uniform_real_distribution<double> unif(0,1);
    vector<double> shift(d),q(d),lo(d),hi(d),priority(d),delta(d);vector<int> ids;vector<Event> ev;
    for(auto& c:cs){
        int need=k;
        fill(priority.begin(),priority.end(),0.);
        for(int j=0;j<d;j++){
            auto &v=c.a[j];lo[j]=v.start.front();hi[j]=v.start.back()+v.len.back();
            shift[j]=unif(gen);
        }
        ids.clear();
        for(int i=0;i<n;i++){
            double mn=0,mx=0;
            for(int j=0;j<d;j++){
                double t=abs(.5*(lo[j]+hi[j])-x[i*d+j]),h=.5*(hi[j]-lo[j]);
                if(circ[j])t=min(t,1-t);
                double l=max(0.,t-h),b=circ[j]?min(.5,t+h):t+h;
                mn+=l*l;mx+=b*b;delta[j]=b*b-l*l;
            }
            if(mx<r*r-pad){need--;continue;}
            if(mn>r*r+pad)continue;
            ids.push_back(i);
            for(int j=0;j<d;j++)priority[j]+=delta[j];
        }
        if(axis_mode==1)for(int j=0;j<d;j++)priority[j]=c.a[j].mass;
        int a=max_element(priority.begin(),priority.end())-priority.begin();
        double part=0;auto &ax=c.a[a];
        for(int row=0;row<c.count;row++){
            int ind=0;
            for(int j=0;j<d;j++)if(j!=a){
                double w=u[row*(d-1)+ind++]+shift[j];
                q[j]=c.a[j].draw(w-floor(w));
            }
            ev.clear();
            for(int i:ids){
                double v=r*r;
                for(int j=0;j<d;j++)if(j!=a){
                    double t=abs(x[i*d+j]-q[j]);if(circ[j])t=min(t,1-t);v-=t*t;
                }
                if(v<=0)continue;
                double b=sqrt(v),z0=x[i*d+a];
                if(circ[a]&&b>=.5){ev.emplace_back(0.,1);ev.emplace_back(1.,-1);continue;}
                for(int h=-circ[a];h<=circ[a];h++){
                    double l=z0+h-b,rr=z0+h+b;
                    if(l<hi[a]&&rr>lo[a]){ev.emplace_back(l,1);ev.emplace_back(rr,-1);}
                }
            }
            sort(ev.begin(),ev.end());
            for(size_t j=0;j<ax.start.size();j++)part+=gap_segment(ax.start[j],ax.start[j]+ax.len[j],ev,need);
        }
        total+=c.wt*part/(ax.mass*c.count);used+=c.count;
        varupper+=c.wt*c.wt/(4*c.count);
    }
    stats[2]=used;stats[3]=varupper;return total;
  }catch(...){return -2;}
}
