"""Cross-trajectory and cross-backend checks. No training and no refitting."""
from pathlib import Path
import argparse
import math
from statistics import mean
from phase4.audit import (PANEL, average, close, dump, load_panel,
                          read, stamp, summary_job)
from phase3.audit import norm, dot, add, reject, unit, require


def cross_row(d,j):
    require(d['backend']==j['backend']=='cpu','only same CPU matches are eligible')
    for k in ('arm','seed','state','init','order','torch'):
        require(d[k]==j[k], 'unpaired '+k)
    require(d['ids']==j['lock_order'],'different previews')
    require(d['r']==j['r'] and d['alpha']==j['alpha'],'different geometry')
    require(d['replay']<1e-4,'gradient replay')
    b=j['b']
    f=d['pull']
    for t in d['terminal']:
        stamp(t)
    require(len(f)==2 and len(d['e'])==len(d['terminal'])==2,'tapes')
    for pair in f:
        require(len(pair)==2 and all(len(x)==14 and all(map(math.isfinite,x)) for x in pair),'bad shape')
    def rel(x,y):
        return math.dist(x,y)/max(norm(y),1.e-17)
    errors=[rel(b,d['b'])]
    for i in (0,1):
        errors.extend([rel(d['e'][i],j['draws'][i]['e']),rel(f[i][i],j['draws'][i]['q'])])
    require(max(errors)<=1.e-7, 'crossed tape diagonal inconsistent')
    r=j['r']
    s=unit(b)
    paired=average(f[0][0],f[1][1])
    crossed=average(f[0][1],f[1][0])
    gamma=add(paired,crossed,-1.)
    end=average(*d['e'])
    q=average(j['draws'][2]['q'],j['draws'][3]['q'])
    def slope(v):
        return r*dot(q,reject(v,[s]))/norm(b)
    combined=slope(add(paired,end,-1))
    transmission=slope(add(crossed,end,-1))
    joint=slope(gamma)
    require(close(combined,transmission+joint),'correlation split')
    require(close(combined,summary_job(j)['J_12to34']),'held-out correction slope')
    require(min(norm(paired),norm(crossed))>1.e-17,'undefined direction')
    return dict(arm=j['arm'],seed=j['seed'],combined=combined,transmission=transmission,
                joint=joint,paired_minus_cross=r*dot(q,add(unit(paired),unit(crossed),-1)),
                cos=dot(unit(paired),unit(crossed)),relative_size=norm(gamma)/norm(paired),
                joint_length=r*norm(gamma),diag_error=max(errors),replay=d['replay'],
                seconds=d['total'])


def local_pair(d,j):
    # No external derivatives or held-out scores are used in this table.
    p=d['pull']
    require(len(p)==2 and all(len(a)==2 for a in p),'cross matrix')
    require(all(len(z)==14 and all(map(math.isfinite,z)) for a in p for z in a),'cross vector')
    require(0<=d['replay']<1.e-4 and d['r']>0 and norm(d['b'])>1.e-17,'admissible job')
    for k in ('init','state','order'):
        stamp(d[k])
    for v in d['ids']+d['terminal']:
        stamp(v)
    diag,swap=average(p[0][0],p[1][1]),average(p[0][1],p[1][0])
    gamma=add(diag,swap,-1.)
    require(min(norm(diag),norm(swap))>1.e-17,'degenerate joint directions')
    errors=[None,None,None]
    if j:
        require(d['ids']==j['lock_order'] and d['order']==j['order'],'input streams')
        def discrepancy(x,y):
            return math.dist(x,y)/max(norm(y),1.e-17)
        errors=[discrepancy(d['b'],j['b']),
                max(discrepancy(d['e'][i],j['draws'][i]['e']) for i in (0,1)),
                max(discrepancy(p[i][i],j['draws'][i]['q']) for i in (0,1))]
    return dict(joint_norm=d['r']*norm(gamma),joint_ratio=norm(gamma)/norm(diag),
                joint_cos=dot(unit(diag),unit(swap)),replay=d['replay'],
                error_b=errors[0],error_e=errors[1],error_diag=errors[2])


def crossed(cpu,folder,out):
    rows=[]
    index=[]
    for path in sorted(folder.glob('joint-*.json')):
        d,sha=read(path)
        k=d['arm'],d['seed']
        require(k in PANEL and k[1]<=6804 and d['backend']=='cpu','unplanned auxiliary job')
        require(path.name==f'joint-{k[0]}-{k[1]}.json','wrong auxiliary filename')
        keys=('arm','seed','state','init','order','torch','r','alpha')
        reason='absent' if k not in cpu else ','.join(a for a in keys if d[a]!=cpu[k][a])
        index.append(dict(arm=k[0],seed=k[1],file=path.name,sha256=sha,
                          matched=int(not reason),unmatched=reason,init=d['init'],state=d['state'],
                          **local_pair(d,cpu.get(k))))
        if not reason:
            rows.append(dict(**cross_row(d,cpu[k]),sha256=sha))
    rows.sort(key=lambda row:PANEL.index((row['arm'],row['seed'])))
    dump(out/'cross-sources.csv',index)
    dump(out/'cross.csv',rows)
    if index:
        lines=['# 同一作业内的交叉反传','',
               '每个作业内交换终端梯度。下表只比较该作业内原配对和交换配对的向量。'
               '这里的长度和余弦可由作业独立算出，没有使用另一作业的未来打分。'
               '长度为干预半径乘两种平均向量之差的范数，放大 10⁶ 倍。它没有正负方向，不能当作损失降低。'
               '相对长度为该差的范数除以原配对平均向量的范数。','',
               '|组别|起点|长度|相对长度|原配对与交换的余弦|与主作业对角反传最大相对误差|配对情况|',
               '|---|---:|---:|---:|---:|---:|---|']
        for v in index:
            err=f"{v['error_diag']:.3g}" if v['error_diag'] is not None else '缺主作业'
            lines.append(f"|{v['arm']}|{v['seed']}|{v['joint_norm']*1e6:.3f}|{v['joint_ratio']:.4f}|"
                         f"{v['joint_cos']:.7f}|{err}|{v['unmatched'] or '一致'}|")
        lines+=['','[完整数据与 SHA-256](cross-sources.csv)。state 表示第 33 步的参数摘要，r 表示半径，'
                'absent 表示主作业缺失。存在差异的行只能作本作业内的无符号检查，未用于跨作业的有符号收益。'
                '同一运行器标签并不保证逐位一致，保存的摘要不足以确证具体成因。']
        (out/'local.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    if not rows:
        return rows
    text=['# 交换终端梯度的补充检查','',
          '只使用能和 GitHub CPU 主作业核对的记录。检查初始化、第 33 步参数、顺序、静态向量、两次预演、两个末端直接投影和两条对角伴随。'
          '详见[补充方案](../CROSS.md)和[原始数值](cross.csv)。','',
          '下表为预演 1、2 向盲评 3、4 的有序划分。前三个数值列是局部旋转斜率，联合传播等于分开取均值的传播贡献加同轨相关贡献。'
          '最后一个损失差改用两个归一化方向，正值表示同轨配对方向的一阶表现比交换终端后的方向好。量纲均为 10⁻⁶ nats/图。'
          '余弦比较这两个单位方向。每行两条对角重放都须与主文件吻合。','',
          '|优化器|种子|联合传播|分开取均值|同轨相关|归一化方向差|余弦|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('W','R'):
        group=[v for v in rows if v['arm']==arm]
        if not group:
            continue
        for v in group+[dict(seed='平均',**{k:mean(x[k] for x in group) for k in
                     ('combined','transmission','joint','paired_minus_cross','cos')})]:
            line=[arm,str(v['seed'])]+[f"{v[k]*1e6:+.4f}" for k in
                     ('combined','transmission','joint','paired_minus_cross')]+[f"{v['cos']:.6f}"]
            text.append('|'+'|'.join(line)+'|')
    text.extend(['',f"完成 {len(index)}/8 份补充计算，可与主矩阵核对的为 {len(rows)}/8。来源与未配对原因见[核对清单](cross-sources.csv)。"
                 f"最大对角或参考向量相对误差为 {max(v['diag_error'] for v in rows):.3g}。"
                 '这组比较没有对交换后的方向执行有限干预。同轨相关可以来自网络状态、随机批次、读出排除规则等多种因素，无法单独识别相位或优化器记忆。'])
    (out/'cross.md').write_text('\n'.join(text)+'\n',encoding='utf8',newline='\n')
    return rows


def across(cpu,cuda,out):
    rows=[]
    for k in PANEL:
        if k not in cpu or k not in cuda:
            continue
        c,g=cpu[k],cuda[k]
        require(c['backend']=='cpu' and g['backend']=='cuda','wrong backend')
        x,y=summary_job(c),summary_job(g)
        checkids=all(i[v]==j[v] for i,j in zip(c['draws'],g['draws'],strict=True)
                     for v in ('ids','probe_ids','suffix_ids','crop_rng'))
        require(c['order']==g['order'] and checkids, 'different streams')
        row=dict(arm=k[0],seed=k[1],order_match=int(checkids),init_match=int(c['init']==g['init']),
                 state_match=int(c['state']==g['state']),alpha_match=int(c['alpha']==g['alpha']),
                 full_cos=dot(c['unit']['full'],g['unit']['full']))
        for col in ('J','J12','J34','Z','R_q','D','diff_full_base','diff_full_ref','diff_full_pool',
                  'diff_full_all','diff_full_end','diff_corr_ref','diff_corr_all'):
            row['cpu_'+col],row['cuda_'+col]=x[col],y[col]
            row['bias_'+col]=x[col]-y[col]
            row['same_'+col]=int((x[col]>0)==(y[col]>0) and (x[col]<0)==(y[col]<0))
        rows.append(row)
    dump(out/'hardware.csv',rows)
    if not rows:
        return rows
    lines=['# 两个平台的数值检查','',
           f"可按初始化编号和优化器核对的文件共 {len(rows)} 对。索引排列、每次重抽的训练与读出集合和增强生成器状态均已核对。"
           f"初值哈希相同 {sum(v['init_match'] for v in rows)} 对，第 33 步参数哈希相同 {sum(v['state_match'] for v in rows)} 对。"
           f"完整方向在相应块系数上的最小余弦为 {min(v['full_cos'] for v in rows):.12f}。"
           '复用种子不能增加独立样本量。GPU 与 CPU 代码可能因初值舍入、浮点运算次序等细节发生分歧。','',
           '|指标|符号相同|最大绝对偏差（原始单位）|符号不一致|','|---|---:|---:|---|']
    for ck in rows[0]:
        if not ck.startswith('same_'):
            continue
        col=ck[5:]
        wrong='、'.join(f"{v['arm']}{v['seed']}" for v in rows if not v[ck]) or '无'
        lines.append(f"|{col}|{sum(v[ck] for v in rows)}/{len(rows)}|"
                     f"{max(abs(v['bias_'+col]) for v in rows):.4g}|{wrong}|")
    lines+=['','J 和配对差使用 nats/图，Z、R_q、D 为平方单位。配对差定义为对照损失减候选损失。'
              '表中原始量没有乘一百万。详细记录见[逐项差值](hardware.csv)。']
    (out/'hardware.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    cpu=load_panel(root/'cpu',partial=True)[0]
    cuda=load_panel(root/'cuda',partial=True)[0]
    print('matched cross',len(crossed(cpu,root/'cross',args.out)))
    print('matched platforms',len(across(cpu,cuda,args.out)))
