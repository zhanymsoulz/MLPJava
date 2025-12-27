package mlp.loss;

public class MSE implements RegressionLoss, ClassificationLoss {
    @Override
    public double perPattern(double[] target, double[] output) {
        double sum = 0.0;
        for (int i = 0; i < target.length; i++) {
            double e = target[i] - output[i];
            sum += e * e;
        }
        return sum / target.length;
    }
    
    @Override
    public double classificationErrorPerPattern(double[] target, double[] output) {
        int targetIndex = -1;
        int outputIndex = -1;
        double maxOutput = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < output.length; i++) {
            if (output[i] > maxOutput) {
                maxOutput = output[i];
                outputIndex = i;
            }
        }
        for (int i = 0; i < target.length; i++) {
            if (target[i] == 1.0) {
                targetIndex = i;
                break;
            }
        }
        return (targetIndex == outputIndex) ? 0.0 : 1.0;
    } }
// class CrossEntropyLoss implements ClassificationLoss {
//     @Override
//     public double classificationErrorPerPattern(double[] target, double[] output) {
//         double epsilon = 1e-15; // small constant to avoid log(0)
//         double sum = 0.0;
//         for (int i = 0; i < target.length; i++) {
//             double o = Math.max(epsilon, Math.min(1 - epsilon, output[i])); // clamp output
//             sum += target[i] * Math.log(o);
//         }
//         return -sum;
//     }
    
// }