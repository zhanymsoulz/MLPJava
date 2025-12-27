// src/main/java/app/ExperimentConfigLoader.java
package app;

import mlp.activation.Activation;
import mlp.activation.ActivationFactory;

import java.io.FileInputStream;
import java.io.IOException;
import java.util.Properties;

public final class ExperimentConfigLoader {
    private ExperimentConfigLoader() {}

    public static ExperimentConfig load(String key) throws IOException {
        String path = "configs/" + key + ".properties";

        Properties p = new Properties();
        try (FileInputStream in = new FileInputStream(path)) {
            p.load(in);
        }

        String name = req(p, "name");
        String trainPath = req(p, "trainPath");
        String testPath = opt(p, "testPath"); // may be null

        int[] topology = parseIntArray(req(p, "topology"));
        Activation hidden = ActivationFactory.fromString(req(p, "hiddenActivation"));
        Activation output = ActivationFactory.fromString(req(p, "outputActivation"));

        double eta = Double.parseDouble(req(p, "eta"));
        double mu = Double.parseDouble(req(p, "mu"));
        int epochs = Integer.parseInt(req(p, "epochs"));

        boolean scaleInputs = Boolean.parseBoolean(req(p, "scaleInputs"));
        boolean scaleOutputs = Boolean.parseBoolean(req(p, "scaleOutputs"));

        return new ExperimentConfig(
                name, trainPath, testPath,
                topology, hidden, output,
                eta, mu, epochs,
                scaleInputs, scaleOutputs
        );
    }

    private static String req(Properties p, String key) {
        String v = p.getProperty(key);
        if (v == null || v.trim().isEmpty()) {
            throw new IllegalArgumentException("Missing required property: " + key);
        }
        return v.trim();
    }

    private static String opt(Properties p, String key) {
        String v = p.getProperty(key);
        return (v == null || v.trim().isEmpty()) ? null : v.trim();
    }

    private static int[] parseIntArray(String s) {
        String[] parts = s.split(",");
        int[] a = new int[parts.length];
        for (int i = 0; i < parts.length; i++) {
            a[i] = Integer.parseInt(parts[i].trim());
        }
        return a;
    }
}
