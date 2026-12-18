    // Called by the existing ggml thread team when the user explicitly requests top-k.
    // Only surviving logits are materialized; -infinity marks out-of-set entries.
    // This is for top-k sampling with no logit processors before top-k.
    std::optional<Query<D>> pending;
    float gate,cut;
    alignas(128) double transformed[D];
    int kept[MAX_PART];
    std::atomic<int> next{0};
    template<bool group,bool dual> void work(const float*x,float*y,int ith,int nth,int k,void*team,void(*sync)(void*),int*counts) {
        Phases elapsed;
        const int m=group?k+lag:std::min(2*k,MAX_K);
        if(ith==0){
            counts[0]=0;
            for(int j=0;j<D;j++) if(!(abs(x[j])<=262144.f)){counts[0]=-2;break;}
            if(q80 && counts[0]!=-2)activation(x);
        }
        if(q80)sync(team);
        if constexpr(group){
            const float* input=q80?decoded:x;
            for(int i=D*ith/nth;i<D*(ith+1)/nth;i++){
                const double *w=axes.T+size_t(i)*D;
                float64x2_t a={},b={},c={},d={};
                for(int j=0;j<D;j+=8){
                    auto p=vld1q_f32(input+j),r=vld1q_f32(input+j+4);
                    a=vfmaq_f64(a,vcvt_f64_f32(vget_low_f32(p)),vld1q_f64(w+j));
                    b=vfmaq_f64(b,vcvt_f64_f32(vget_high_f32(p)),vld1q_f64(w+j+2));
                    c=vfmaq_f64(c,vcvt_f64_f32(vget_low_f32(r)),vld1q_f64(w+j+4));
                    d=vfmaq_f64(d,vcvt_f64_f32(vget_high_f32(r)),vld1q_f64(w+j+6));
                }
                transformed[i]=vaddvq_f64(vaddq_f64(vaddq_f64(a,b),vaddq_f64(c,d)));
            }
            sync(team);
        }
        if(ith==0 && counts[0]!=-2)pending.emplace(axes,q80?decoded:x,bits,dual,group?transformed:nullptr);
        sync(team); if(ith==0)elapsed.hit();
        if(counts[0]==-2){std::fill(y+ith*v/nth,y+(ith+1)*v/nth,-INFINITY);return;}
        const auto&q=*pending;
        Top& a=local[ith];a.clear(m);
        for(int i=v*ith/nth;i<v*(ith+1)/nth;i++){
            auto meta_i=group?coeff[i].row:meta[i];
            double c=(dot<group?4:8,dual>(q,i)-q.offset)*q.scale*meta_i.scale+q.bias;
            double d=q.err*meta_i.qn+q.pad*(1.+meta_i.wn);
            upper[i]=float(c+d+q.norm*meta_i.residual);
            if constexpr(group){
                if(route==3){a.add(float(c),i);continue;}
                group_hi[i]=float(c+d+q.norm*coeff[i].candidate);
                a.add(float(c-d-q.norm*coeff[i].anchor),i);
            }else a.add(float(c),i);
        }
        sync(team); if(ith==0)elapsed.hit();
        if(ith==0){
            Top top;top.clear(m);
            for(int t=0;t<nth;t++){
                auto &s=local[t];
                for(int b=0;b<s.n;b++)top.add(s.v[b].score,s.v[b].id);
            }
            gate=top.v[0].score;
            cut=-INFINITY;
            counts[0]=0;
            if(!group || route!=2){
                Top seed;seed.clear(k);
                for(int j=0;j<m;j++){
                    int i=top.v[j].id;
                    seed.add(exact(x,i),i);
                }
                cut=seed.v[0].score;
                counts[0]=m;
            }
            next.store(0,std::memory_order_relaxed);
        }
        sync(team); if(ith==0)elapsed.hit();
        int n4=0,n8=0;
        constexpr int block=512;
        for(;;){
            int from=next.fetch_add(block,std::memory_order_relaxed);
            if(from>=v)break;
            const int to=min(from+block,v);
            for(int i=from;i<to;i++){
                bool ok=!group||route==3||group_hi[i]>=gate;
                n4+=ok;
                if(ok && upper[i]>=cut){
                    y[i]=exact(x,i);n8++;
                }else y[i]=-INFINITY;
            }
        }
        partials[ith]=n4;kept[ith]=n8;
        sync(team); if(ith==0)elapsed.hit();
        if(ith==0){
            counts[1]=std::accumulate(kept,kept+nth,0);
            counts[2]=std::accumulate(partials,partials+nth,0);
            counts[3]++;
        }
    }
    void worker(const float*x,float*y,int ith,int nth,int k,bool dual,void*team,
                void(*sync)(void*),int*counts)override{
        if(path && !q80 && D==640 && v==262144 && (route==3 || bits==8)) {
            if(coeff){
                if(dual)sparse_work<true,true>(x,y,ith,nth,k,team,sync,counts);
                else sparse_work<true,false>(x,y,ith,nth,k,team,sync,counts);
            }else{
                if(dual)sparse_work<false,true>(x,y,ith,nth,k,team,sync,counts);
                else sparse_work<false,false>(x,y,ith,nth,k,team,sync,counts);
            }
            return;
        }
        if(coeff){
            if(dual)work<true,true>(x,y,ith,nth,k,team,sync,counts);
            else work<true,false>(x,y,ith,nth,k,team,sync,counts);
        }else{
            if(dual)work<false,true>(x,y,ith,nth,k,team,sync,counts);
            else work<false,false>(x,y,ith,nth,k,team,sync,counts);
        }
    }
