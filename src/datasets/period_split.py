# 役割: 学習・評価の期間重複を拒否し、履歴を含めてサンプルを期間内に限定する。
from datetime import datetime, timedelta


def select_period(samples, config, split):
    protocol = config.get('experiment', {})
    periods = protocol.get('periods')
    if not periods:
        return samples
    train, evaluation = periods['train'], periods['evaluation']
    def bounds(item):
        return datetime.fromisoformat(item['start']), datetime.fromisoformat(item['end']) + timedelta(days=1)
    a,b = bounds(train); c,d = bounds(evaluation)
    if not a < b or not c < d or max(a,c) < min(b,d):
        raise ValueError('学習期間と評価期間が不正、または重複しています')
    start,end = bounds(periods[split])
    selected=[]
    for row in samples:
        stamp=datetime.fromisoformat(row['time'].replace('Z',''))
        # 索引作成時の9時刻と過去30日間の履歴が、両方とも同じ分割内にあることを要求。
        earliest=stamp-timedelta(hours=max((len(row['frames'])-1)*config['data']['time_interval_hours'],
                                           (len(row['history'])-1)*24))
        if start <= earliest and stamp < end:
            selected.append(row)
    return selected


def select_physical(pool, config):
    periods=config.get('experiment', {}).get('periods')
    if not periods:
        return pool
    start=datetime.fromisoformat(periods['train']['start'])
    end=datetime.fromisoformat(periods['train']['end'])+timedelta(days=1)
    return [r for r in pool if start <= datetime.fromisoformat(r['time'].replace('Z','')) < end]
