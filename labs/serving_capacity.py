"""第 16 章。纯 Python，时间用 ms，服务率用 req/s。"""
from math import ceil, isclose


def replay(arrivals, replicas=1):
    """同长请求，先来先服务，分给最早可用的副本。首 token 随 Prefill 返回。"""
    free = [0] * replicas
    for arrival in sorted(arrivals):
        rank = min(range(replicas), key=free.__getitem__)
        start = max(arrival, free[rank])
        tokens = [start + 40 + i * 15 for i in range(5)]
        free[rank] = tokens[-1]
        yield arrival, tokens


def score(rows, window_ms, first_limit=100, mean_limit=20):
    """每个提交占一行，None 表示失败。窗口结束后追踪到终态。"""
    first, good = [], 0
    for arrival, times in rows:
        if not times:
            continue
        ttft = times[0] - arrival
        first.append(ttft)
        n = len(times) - 1
        good += ttft <= first_limit and (not n or times[-1] - times[0] <= mean_limit * n)
    p95 = sorted(first)[ceil(0.95 * len(first)) - 1] if first else None
    return p95, good / len(rows), 1000 * good / window_ms


def plans(instances, p_rate, batch, step_ms, output):
    """output 为平均输出长度。只计计算容量，交付链路需另外核算。"""
    if output < 1:
        raise ValueError("output must be at least one token")
    if output == 1:
        yield instances, 0, instances * p_rate
        return
    d_rate = 1000 * batch / step_ms / (output - 1)
    for p in range(1, instances):
        d = instances - p
        yield p, d, min(p * p_rate, d * d_rate)


if __name__ == "__main__":
    assert list(replay([0, 20]))[-1] == (20, [140, 155, 170, 185, 200])
    assert score([(0, [40]), (1, None)], 1000) == (40, 0.5, 1)
    assert score([(0, None)], 1000) == (None, 0, 0)
    assert score([(0, [40, 65])], 1000) == (40, 0, 0)
    for gap, replicas, expected in [(100, 1, (40, 1, 10)), (20, 1, (760, .1, 1)),
                                    (20, 2, (280, .4, 4))]:
        rows = list(replay(range(0, 10 * gap, gap), replicas))
        observed = score(rows, 1000)
        assert observed == expected
        print(f"gap={gap} replicas={replicas} P95/attainment/goodput={observed}")
    assert list(plans(2, 20, 0, 0, 1)) == [(2, 0, 40)]
    # 一条输出 1 个 token，另一条输出 3 个，平均需要 D 解码一步。
    assert list(plans(2, 20, 1, 100, (1 + 3) / 2)) == [(1, 1, 10)]
    for name, args, best_p in [("A", (4, 48, 28, 128), 3), ("B", (31.25, 64, 21, 1024), 1)]:
        choices = list(plans(4, *args))
        assert max(choices, key=lambda row: row[-1])[0] == best_p
        for p, d, rate in choices:
            print(f"{name} {p}P:{d}D  limit={rate:.2f}  trial={.8 * rate:.2f}")
    assert isclose(max(x[-1] for x in plans(16, 31.25, 64, 21, 1024)), 14 * 64000 / 21 / 1023)
