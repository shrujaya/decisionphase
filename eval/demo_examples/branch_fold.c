int clamp_and_mix(int x, int y) {
    int bias = 8 * 4;
    int mask = (1 << 4) - 1;
    int a = (x + 0) * 1;
    int b = (y & mask) ^ (y & mask);
    int res = a + b + bias;
    if (res < 0) {
        return 0;
    }
    if (res > 255) {
        return 255;
    }
    return res;
}
