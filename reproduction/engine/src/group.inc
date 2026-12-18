    // The first pass uses only the 4-bit bank, row metadata and the transformed query.
    // No original BF16 row is touched until the threshold has been fixed.
    template<bool dual> int grouped(const float*x,int k,int parts,int*ids,float*out,int*counts,float*ub){
        const int m=k+lag;
        if(m>MAX_K || lag<1)return -4;
        const Query<D> q(axes,q80?decoded:x,-4,dual);
        const int policy=route;
        jobs(parts,[&](int j){
            Top& a=local[j];a.clear(m);
            int from=j*v/parts,to=(j+1)*v/parts;
            for(int i=from;i<to;i++){
                auto info=coeff[i];
                auto p=info.row;
                double c=(dot<4,dual>(q,i)-q.offset)*q.scale*p.scale+q.bias;
                double delta=q.err*p.qn+q.pad*(1.+p.wn);
                double u=c+delta;
                double g=u+q.norm*info.candidate;
                double low=c-delta-q.norm*info.anchor;
                upper[i]=float(u+q.norm*p.residual);
                group_hi[i]=float(g);
                if(ub){
                    ub[i]=upper[i];
                    ub[v+i]=float(c-delta-q.norm*p.residual);
                    ub[2*v+i]=float(g);
                    ub[3*v+i]=float(low);
                }
                a.add(float(low),i);
            }
        });
        Top witnesses;witnesses.clear(m);
        for(int j=0;j<parts;j++){
            auto& a=local[j];
            for(int b=0;b<a.n;b++)witnesses.add(a.v[b].score,a.v[b].id);
        }
        const float threshold=witnesses.v[0].score;
        float cutoff=-INFINITY;
        if(policy==1){
            Top seed;seed.clear(k);
            for(int j=0;j<m;j++){
                int i=witnesses.v[j].id;
                if(!(group_hi[i]>=threshold))return -5;
                seed.add(exact(x,i),i);
            }
            cutoff=seed.v[0].score;
        }
        if(ub){ub[4*v]=threshold;ub[4*v+1]=cutoff;}
        jobs(parts,[&](int j){
            Top& a=local[j];a.clear(k);
            int n4=0;
            for(int i=j*v/parts;i<(j+1)*v/parts;i++){
                bool eligible=group_hi[i]>=threshold;
                n4+=eligible;
                if(eligible&&upper[i]>=cutoff){a.add(exact(x,i),i);a.seen++;}
            }
            partials[j]=n4;
        });
        Top all;all.clear(k);
        int n4=0,seen=0;
        for(int j=0;j<parts;j++){
            auto& a=local[j];seen+=a.seen;n4+=partials[j];
            for(int b=0;b<a.n;b++)all.add(a.v[b].score,a.v[b].id);
        }
        if(all.n!=k)return -3;
        counts[0]=policy==1?m:0;counts[1]=seen;counts[2]=n4;
        all.output(ids,out);
        return 0;
    }
