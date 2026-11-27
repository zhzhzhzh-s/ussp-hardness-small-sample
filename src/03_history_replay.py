"""历史回放闭环：不冒充新增物理实验。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from config import ensure_out

OUT=ensure_out()
P3=OUT/'阶段3_闭环回放'; P3.mkdir(parents=True,exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
FEATURES=['diameter_mm','amplitude_um','time_s','shot_count']
TARGETS=['surface_hardness_hv','auc_0_800_hv_um']
SEED_IDS_PREFERRED=['d3_A25_t90_n10','d3_A25_t120_n10','d3_A25_t180_n10']

def pick_seed_ids(df,k=3):
    """初始已知池：优先用预设的中心条件，缺失时退回固定种子的随机抽样。"""
    available=[c for c in SEED_IDS_PREFERRED if c in set(df.condition_id)]
    if len(available)>=k:
        return available[:k]
    ids=list(df.condition_id.unique())
    rng=np.random.default_rng(42)
    return list(rng.choice(ids,size=min(k,len(ids)),replace=False))

def fit_predict(df,known,test_idx):
    sx=StandardScaler().fit(df.loc[known,FEATURES]); Xk=sx.transform(df.loc[known,FEATURES]); Xt=sx.transform(df.loc[test_idx,FEATURES])
    means=[]; stds=[]; errs=[]
    for target in TARGETS:
        y=df[target].to_numpy(float); scale=np.std(y) or 1
        kernel=ConstantKernel(1.0)*Matern(length_scale=np.ones(4),nu=1.5)+WhiteKernel(0.05)
        gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,optimizer=None,random_state=42)
        gp.fit(Xk,y[known]); mean,std=gp.predict(Xt,return_std=True)
        means.append(mean); stds.append(std/scale); errs.extend(((mean-y[test_idx])/scale).tolist())
    return np.column_stack(means),np.mean(np.column_stack(stds),axis=1),float(np.sqrt(np.mean(np.square(errs))))

def replay_active(df,seeds=None):
    seeds=pick_seed_ids(df) if seeds is None else seeds
    known=[df.index[df.condition_id.eq(x)][0] for x in seeds]; rows=[]; order=[]
    while len(known)<len(df)-1:
        pool=[i for i in df.index if i not in known]
        _,unc,rmse=fit_predict(df,known,pool)
        rows.append({'known_conditions':len(known),'normalized_pool_rmse':rmse,'strategy':'不确定性主动选择'})
        pick=pool[int(np.argmax(unc))]; known.append(pick); order.append(df.loc[pick,'condition_id'])
    pool=[i for i in df.index if i not in known]
    if pool:
        _,_,rmse=fit_predict(df,known,pool); rows.append({'known_conditions':len(known),'normalized_pool_rmse':rmse,'strategy':'不确定性主动选择'})
    return pd.DataFrame(rows),order

def replay_random(df,seeds=None,n_runs=300):
    seeds=pick_seed_ids(df) if seeds is None else seeds
    rng=np.random.default_rng(42); seed=[df.index[df.condition_id.eq(x)][0] for x in seeds]; allrows=[]
    rest=[i for i in df.index if i not in seed]
    for run in range(n_runs):
        order=list(rng.permutation(rest)); known=seed.copy()
        for pick in order[:-1]:
            pool=[i for i in df.index if i not in known]
            _,_,rmse=fit_predict(df,known,pool)
            allrows.append({'run':run,'known_conditions':len(known),'normalized_pool_rmse':rmse})
            known.append(int(pick))
    raw=pd.DataFrame(allrows)
    agg=raw.groupby('known_conditions').normalized_pool_rmse.agg(['mean','std']).reset_index()
    agg['strategy']='随机选择（300次均值）'
    return raw,agg

def main():
    df=pd.read_csv(OUT/'数据_工艺条件汇总.csv',encoding='utf-8-sig').reset_index(drop=True)
    seeds=pick_seed_ids(df)
    active,order=replay_active(df,seeds); raw,random=replay_random(df,seeds)
    compare=active.merge(random[['known_conditions','mean','std']],on='known_conditions',how='left')
    compare['relative_improvement_vs_random_pct']=(random.set_index('known_conditions')['mean'].reindex(compare.known_conditions).to_numpy()-compare.normalized_pool_rmse)/random.set_index('known_conditions')['mean'].reindex(compare.known_conditions).to_numpy()*100
    active.to_csv(P3/'数据_主动回放轨迹.csv',index=False,encoding='utf-8-sig'); random.to_csv(P3/'数据_随机基线.csv',index=False,encoding='utf-8-sig'); compare.to_csv(P3/'数据_闭环对比.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9,5.5)); ax.plot(active.known_conditions,active.normalized_pool_rmse,'o-',label='不确定性主动选择',lw=2); ax.plot(random.known_conditions,random['mean'],'s--',label='随机选择均值',lw=2); ax.fill_between(random.known_conditions,random['mean']-random['std'],random['mean']+random['std'],alpha=.18); ax.set(xlabel='已知独立工艺条件数',ylabel='未观测池归一化RMSE',title='历史数据回放：建模—选点—更新闭环'); ax.grid(alpha=.25); ax.legend(); plt.tight_layout(); plt.savefig(P3/'图4_历史回放闭环.jpg',dpi=220,bbox_inches='tight'); plt.close()
    mean_imp=float(compare.relative_improvement_vs_random_pct.mean())
    report=f'''# 阶段3：历史回放科研闭环\n\n## 验证定位\n\n这是基于{df.condition_id.nunique()}组既有实验的离线历史回放，不是新增物理实验。将{len(seeds)}组中心条件作为初始数据，其余条件视为未知实验池；每轮训练高斯过程，按平均预测不确定性选择下一组，再揭示该组历史真实值并更新模型。随机策略重复300次作为基线。\n\n## 初始条件\n\n{chr(10).join(f'- {x}' for x in pick_seed_ids(df))}\n\n## 主动选择顺序\n\n{chr(10).join(f'{i+1}. {x}' for i,x in enumerate(order))}\n\n## 结果\n\n{compare.to_markdown(index=False,floatfmt='.3f')}\n\n全轨迹平均相对随机基线改善为 **{mean_imp:.1f}%**。由于样本池仅{df.condition_id.nunique()}组，此数值只证明闭环代码和选点逻辑能够接受历史回放检验，不能外推为真实实验成本节省比例。\n\n## 完整科研循环\n\n1. 数据审计：修复表面行错位和汇总行污染。\n2. 假设：工艺参数影响硬度梯度，主动选点可提高小样本学习效率。\n3. 建模：LOCO评估、受约束曲线拟合和高斯过程不确定性。\n4. 验证：受控效应Bootstrap与历史池闭环回放。\n5. 结论：现有数据主要支持共性深度规律；工艺效应需要正交补点。\n6. 下一轮：按质量复核—正交扩展—时间补点执行8组实验。\n'''
    (P3/'阶段3_历史回放闭环报告.md').write_text(report,encoding='utf-8')
    summary={'mean_relative_improvement_vs_random_pct':mean_imp,'initial_conditions':len(seeds),'pool_conditions':int(df.condition_id.nunique()),'random_runs':300,'selection_order':order}; (P3/'阶段3_摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
