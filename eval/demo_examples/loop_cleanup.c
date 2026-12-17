int compute_score(int n, int scale, int enable_bonus) {
    int total = 0;
    int unused = n * 42 + 7;
    if (0) {
        total += unused;
    }
    for (int i = 0; i < n; ++i) {
        int factor = scale * 2 + 4;
        if (enable_bonus) {
            total += i * factor;
        } else {
            total += i * factor;
        }
    }
    return total + (10 - 10);
}
