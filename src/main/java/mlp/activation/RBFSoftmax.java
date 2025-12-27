// // package mlp.activation;

// public class RBFSoftmax implements Activation {

//     @Override
//     public double f(double x) {
//         // TODO Auto-generated method stub
//         throw new UnsupportedOperationException("Unimplemented method 'f'");
//     }

//     @Override
//     public double dfFromOut(double out) {
//         // TODO Auto-generated method stub
//         throw new UnsupportedOperationException("Unimplemented method 'dfFromOut'");
//     }

// }
// //     public double[] f(Double[] z) {
// //         double max = z[0];
// //         for (int i = 1; i < z.length; i++) max = Math.max(max, z[i]);

// //         double sum = 0.0;
// //         double[] exp = new double[z.length];
// //         for (int i = 0; i < z.length; i++) {
// //             exp[i] = Math.exp(z[i] - max);
// //             sum += exp[i];
// //         }

// //         Double[] out = new Double[z.length];
// //         for (int i = 0; i < z.length; i++) out[i] = exp[i] / sum;
// //         return (double[]) out;
// //     }

// //     @Override public Double[] dfFromOut(Double[] out) {
// //         throw new UnsupportedOperationException("Softmax derivative requires vector output.");
// //     }

// //     @Override
// //     public Double[] f(Double z) {
// //         double max = z[0];
// //         for (int i = 1; i < z.length; i++) max = Math.max(max, z[i]);

// //         double sum = 0.0;
// //         double[] exp = new double[z.length];
// //         for (int i = 0; i < z.length; i++) {
// //             exp[i] = Math.exp(z[i] - max);
// //             sum += exp[i];
// //         }

// //         double[] out = new double[z.length];
// //         for (int i = 0; i < z.length; i++) out[i] = exp[i] / sum;
// //         return out;

// //     }
    
// // }
