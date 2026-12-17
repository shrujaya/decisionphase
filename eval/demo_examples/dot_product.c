int weighted_sum(const int *xs, int n, int stride, int weight) {
    int acc = 0;
    int scale = weight * 3 + 1;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int val = xs[idx];
        acc += val * scale;
    }
    return acc;
}
