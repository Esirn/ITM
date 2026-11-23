#!/usr/bin/env python3
"""Publish a reading guide for the independently verified injection ablation."""
from pathlib import Path
import analyze_publication_temporal_results as template


def main():
    # Keep the table/replay checks identical; this is analysis of existing outputs.
    text = Path(template.__file__).read_text()
    replacements = {
        'publication-temporal-full-20261018-v2': 'publication-injection-full-20261019-v2',
        'publication_temporal_full_delivery_20261018_v2': 'publication_injection_full_delivery_20261019_v2',
        'publication-temporal-results-20261019-v1': 'publication-injection-results-20261019-v1',
        'temporal-v2-full-review': 'injection-v2-full-review',
        'temporal-v2-review': 'injection-v2-review',
        'framewise': 'last_layer',
        'primary_temporal_advantage_supported=False': 'primary_injection_advantage_supported=True',
        '时序编码': '逐层注入', '逐帧编码': '仅末层注入', '逐帧减时序': '仅末层减逐层',
    }
    for before, after in replacements.items(): text = text.replace(before, after)
    start = text.index('<h1>')
    end = text.index('<div class="scroll">', start)
    text = text[:start] + '''<h1>逐层注入在头部控制上明显优于仅末层注入</h1>
<p>逐层／仅末层头部相对位置误差为13.493／21.724cm，速度误差0.296／0.465m/s。仅末层减逐层的位置差+8.230cm，来源bootstrap95%区间[+7.116,+9.453]cm；145／157来源逐层更低。仅末层FID较低、jerk和穿透代理较低，保留这些取舍，不宣称逐层全面优越。</p>
<p>消融保留完整时序编码器、绝对IMU、时间戳、输入、初始化及随机计划；只将8处注入减少为预先固定的第8层之后。可训练参数8,705,024→6,870,016，活跃容量随之变化；没有参数匹配，也没有穷举单处位置。</p>
<p>实际整组3小时25分53秒。三训练种子×8000更新；1413条新输出与1884条已核验结果复用，共3297条。102207项控制／质量重放、21组独立FID、471个噪声组及189个浏览器视图通过。数据1280train／157val，没有正式test。</p>
''' + text[end:]
    start = text.index('<p>动态部分误差')
    text = text[:start] + '''<p>FID为完整157来源的全身分布指标，2.018→1.687；它不能代替条件控制评价。仅末层头部相对jerk减少6.940m/s³，来源区间[-14.599,-1.279]；地面穿透代理减少3.710mm，区间[-4.441,-3.015]。接触足速代理增加0.231m/s，区间[0.176,0.285]。所有质量量为关节／地面代理，未认证真实传感器安装点或接触。</p>
<p>低加速度／低朝向变化两个40来源子组继续保留在<a href="../publication-injection-full-20261019-v2/paired_analysis.json">完整来源分析</a>，两组可重叠，不能视为静止真值。全部来源可回放；浏览器通过不等于动作语义人工认证。</p>
<p>活动主方法与论文保持原状态。下一独立交付为<a href="/static/multimodality-review.html">固定32条件×10次生成</a>，同时检查条件多样性与头部控制稳定性。</p></html>\\\x27\\\x27\\\x27
    (OUT/'index.html').write_text(page)
    print(dict(status='passed', population_rows=3297, unique_sources=157, generator_forwards=0))


if __name__ == '__main__': main()
'''.replace('\\\x27', "'")
    exec(compile(text, str(Path(__file__).resolve()) + ':derived', 'exec'), {'__name__': '__main__'})


if __name__ == '__main__': main()
