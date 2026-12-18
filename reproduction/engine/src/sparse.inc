    // Only for the opt-in private sampler. It returns exactly k pairs to the
    // caller, not a tensor of probabilities or a sparse replacement for logits.
    alignas(128) Hit chosen[MAX_K];
    alignas(128) Top finalists;
    template<bool four,bool dual> void sparse_work(const float*x,float*y,int ith,int nth,int k,void*team,void(*sync)(void*),int*counts) {
        Phases elapsed;
        const int m=std::min(MAX_K,k+(ns_extra>=0?ns_extra:(four?16:k)));
        if(ith==0){
            counts[0]=0;
            for(int j=0;j<D;j++)if(!(abs(x[j])<=262144.f)){counts[0]=-2;break;}
        }
        if constexpr(four){
            for(int i=D*ith/nth;i<D*(ith+1)/nth;i++){
                const double *w=axes.T+size_t(i)*D;
                float64x2_t a={},b={},c={},d={};
                for(int j=0;j<D;j+=8){
                    auto p=vld1q_f32(x+j),r=vld1q_f32(x+j+4);
                    a=vfmaq_f64(a,vcvt_f64_f32(vget_low_f32(p)),vld1q_f64(w+j));
                    b=vfmaq_f64(b,vcvt_f64_f32(vget_high_f32(p)),vld1q_f64(w+j+2));
                    c=vfmaq_f64(c,vcvt_f64_f32(vget_low_f32(r)),vld1q_f64(w+j+4));
                    d=vfmaq_f64(d,vcvt_f64_f32(vget_high_f32(r)),vld1q_f64(w+j+6));
                }
                transformed[i]=vaddvq_f64(vaddq_f64(vaddq_f64(a,b),vaddq_f64(c,d)));
            }
            sync(team);
        }
        if(ith==0 && counts[0]!=-2)pending.emplace(axes,x,bits,dual,four?transformed:nullptr);
        sync(team); if(ith==0)elapsed.hit();
        if(counts[0]==-2)return;
        const auto&q=*pending;
        Top & shortlist=local[ith];shortlist.clear(m);
        const int lo=v*ith/nth,hi=v*(ith+1)/nth;
        for(int i=lo;i<hi;i++){
            auto u=four?coeff[i].row:meta[i];
            double c=(dot<four?4:8,dual>(q,i)-q.offset)*q.scale*u.scale+q.bias;
            double d=q.err*u.qn+q.pad*(1.+u.wn);
            upper[i]=float(c+d+q.norm*u.residual);
            shortlist.add(float(c),i);
        }
        sync(team); if(ith==0)elapsed.hit();
        if(ith==0){
            Top top;top.clear(m);
            for(int t=0;t<nth;t++){
                auto &s=local[t];
                for(int b=0;b<s.n;b++)top.add(s.v[b].score,s.v[b].id);
            }
            std::copy_n(top.v,m,chosen);
            next.store(0,std::memory_order_relaxed);
        }
        sync(team);
        for(int pos=m*ith/nth;pos<m*(ith+1)/nth;pos++){
            int i=chosen[pos].id;
            chosen[pos].score=exact(x,i);
            upper[i]=-INFINITY;
        }
        sync(team);
        if(ith==0){
            finalists.clear(k);
            for(int j=0;j<m;j++)finalists.add(chosen[j].score,chosen[j].id);
            cut=finalists.v[0].score;
        }
        sync(team); if(ith==0)elapsed.hit();
        Top &winners=local[ith];winners.clear(k);
        int seen=0;
        constexpr int chunk=512;
        for(;;){
            const int first=next.fetch_add(chunk,std::memory_order_relaxed);
            if(first>=v)break;
            int to=std::min(first+chunk,v);
            for(int j=first;j<to;j+=16){
                auto a=vmaxq_f32(vld1q_f32(&upper[j]),vld1q_f32(&upper[j+4]));
                auto b=vmaxq_f32(vld1q_f32(&upper[j+8]),vld1q_f32(&upper[j+12]));
                if(vmaxvq_f32(vmaxq_f32(a,b))<cut)continue;
                for(int i=j;i<j+16;i++)if(upper[i]>=cut){
                    float score=exact(x,i);++seen;
                    if(score>=cut)winners.add(score,i);
                }
            }
        }
        kept[ith]=seen;
        sync(team); if(ith==0){
            elapsed.hit();
            for(int t=0;t<nth;t++){
                auto &s=local[t];
                for(int j=0;j<s.n;j++)finalists.add(s.v[j].score,s.v[j].id);
            }
            finalists.output(ids_out,values_out);
            counts[0]=m;counts[1]=std::accumulate(kept,kept+nth,0);
            counts[2]=v;counts[3]++;
            elapsed.hit();
        }
        (void)y;
    }
