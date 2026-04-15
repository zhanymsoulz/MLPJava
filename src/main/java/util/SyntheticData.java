package util;

import java.io.IOException;

public class SyntheticData implements Datable<Dataset>{
    @Override
    public Dataset readData(String ignoredPath) throws IOException {
        // Example: simple XOR dataset
        int nInputs = 2;
        int nOutputs = 1;
        int nPatterns = 4;

        double[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };

        double[][] outputs = {
            {0},
            {1},
            {1},
            {0}
        };

        return new Dataset(nInputs, nOutputs, nPatterns, inputs, outputs);
    }

    @Override
    public void printDataset(Dataset dataset, int len) {
        System.out.println(dataset.toString());
    }
}
