package util;

import java.io.IOException;

public interface Datable<T> {
    T readData(String path) throws IOException;
    void printDataset(T dataset, int len);
}
