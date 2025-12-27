// src/main/java/util/RandomUtils.java
package util;

import java.util.Random;

public final class RandomUtils {
    private static final Random RNG = new Random(12345);

    private RandomUtils() {}

    public static void setSeed(long seed) {
        RNG.setSeed(seed);
    }

    // Integer random in [low, high]
    public static int randomInt(int low, int high) {
        if (low > high) throw new IllegalArgumentException("low > high");
        return low + RNG.nextInt(high - low + 1);
    }

    // Double random in [low, high]
    public static double randomDouble(double low, double high) {
        if (low > high) throw new IllegalArgumentException("low > high");
        return low + (high - low) * RNG.nextDouble();
    }

    // Fisher-Yates shuffle for an int array (in-place)
    public static void shuffle(int[] a) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = RNG.nextInt(i + 1);
            int tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }
}
