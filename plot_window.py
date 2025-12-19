def slice_window(t, a, b, window_sec: int):
    """
    returns sliced lists (tt, aa, bb) for last window_sec seconds
    """
    if not t:
        return [], [], []

    win = int(window_sec)
    t_end = t[-1]
    t_start = max(0.0, t_end - win)

    # find first index >= t_start (linear scan from end)
    i0 = 0
    for i in range(len(t) - 1, -1, -1):
        if t[i] < t_start:
            i0 = i
            break

    return t[i0:], a[i0:], b[i0:], t_start, t_end
