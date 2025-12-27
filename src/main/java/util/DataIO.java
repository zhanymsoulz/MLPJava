// src/main/java/util/DataIO.java
package util;

import java.io.*;

public final class DataIO implements Datable<Dataset> {

    public DataIO() {}

    // Reads your .dat format:
    // first line: nInputs nOutputs nPatterns
    // then nPatterns lines with (nInputs + nOutputs) doubles
    public Dataset readData(String filePath) throws IOException {
        try (BufferedReader br = new BufferedReader(new FileReader(filePath))) {

            String header = nextNonEmptyLine(br);
            if (header == null) throw new IOException("Empty file: " + filePath);

            String[] h = header.trim().split("\\s+");
            if (h.length < 3) throw new IOException("Bad header in " + filePath);

            int nInputs = Integer.parseInt(h[0]);
            int nOutputs = Integer.parseInt(h[1]);
            int nPatterns = Integer.parseInt(h[2]);

            double[][] inputs = new double[nPatterns][nInputs];
            double[][] outputs = new double[nPatterns][nOutputs];

            int expectedCols = nInputs + nOutputs;

            int p = 0;
            String line;
            while (p < nPatterns && (line = nextNonEmptyLine(br)) != null) {
                String[] parts = line.trim().split("\\s+");
                if (parts.length != expectedCols) {
                    throw new IOException("Bad row at pattern " + p + " in " + filePath
                            + ": expected " + expectedCols + " numbers, got " + parts.length);
                }

                for (int i = 0; i < nInputs; i++) {
                    inputs[p][i] = Double.parseDouble(parts[i]);
                }
                for (int o = 0; o < nOutputs; o++) {
                    outputs[p][o] = Double.parseDouble(parts[nInputs + o]);
                }
                p++;
            }

            if (p != nPatterns) {
                throw new IOException("File ended early: expected " + nPatterns + " patterns, got " + p);
            }

            return new Dataset(nInputs, nOutputs, nPatterns, inputs, outputs);
        }
        catch (IOException e) {
            throw new IOException("Error reading data file " + filePath + ": " + e.getMessage(), e);
        }
    }

    public void printDataset(Dataset dataset, int len) {
        if (dataset == null) {
            System.out.println("Dataset = null");
            return;
        }
        int toPrint = Math.min(len, dataset.nOfPatterns);
        System.out.println("Dataset: inputs=" + dataset.nOfInputs
                + " outputs=" + dataset.nOfOutputs
                + " patterns=" + dataset.nOfPatterns);

        for (int p = 0; p < toPrint; p++) {
            System.out.print("p=" + p + " x=[");
            for (int i = 0; i < dataset.nOfInputs; i++) {
                System.out.print(dataset.inputs[p][i]);
                if (i < dataset.nOfInputs - 1) System.out.print(", ");
            }
            System.out.print("] y=[");
            for (int o = 0; o < dataset.nOfOutputs; o++) {
                System.out.print(dataset.outputs[p][o]);
                if (o < dataset.nOfOutputs - 1) System.out.print(", ");
            }
            System.out.println("]");
        }
    }

    // Equivalent to integerRandomVectoWithoutRepeating in C++
    // Returns howMany unique ints from [min, max] (inclusive), no repeats.
    public static int[] integerRandomVectorWithoutRepeating(int min, int max, int howMany) {
        if (min > max) throw new IllegalArgumentException("min > max");
        int total = max - min + 1;
        if (howMany < 0 || howMany > total) {
            throw new IllegalArgumentException("howMany must be in [0, " + total + "]");
        }

        int[] pool = new int[total];
        for (int i = 0; i < total; i++) pool[i] = min + i;

        int[] selected = new int[howMany];
        for (int i = 0; i < howMany; i++) {
            int idx = RandomUtils.randomInt(0, total - i - 1);
            selected[i] = pool[idx];
            // swap with last available
            pool[idx] = pool[total - i - 1];
        }
        return selected;
    }

    private static String nextNonEmptyLine(BufferedReader br) throws IOException {
        String line;
        while ((line = br.readLine()) != null) {
            line = line.trim();
            if (!line.isEmpty()) return line;
        }
        return null;
    }
}
