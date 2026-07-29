use rand::Rng;

struct DenseLayer {
    input_size: usize,
    output_size: usize,
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
    cached_input: Vec<f64>,
    cached_output: Vec<f64>,
}

impl DenseLayer {
    fn new(input_size: usize, output_size: usize) -> Self {
        let mut weights = Vec::new();
        let mut bias = Vec::new();
        let rows = output_size;
        let cols = input_size;

        let mut rng = rand::rng();

        for _row in 0..rows {
            let mut n_weights = Vec::new();
            for _col in 0..cols {
                let weight: f64 = rng.random_range(-0.5..0.5);
                n_weights.push(weight);
            }
            weights.push(n_weights);
        }

        for _i in 0..output_size {
            bias.push(0.0);
        }

        Self {
            input_size,
            output_size,
            weights,
            bias,
            cached_input: Vec::new(),
            cached_output: Vec::new(),
        }
    }
}

pub struct Network {
    input_size: usize,
    layers: Vec<DenseLayer>,
    learning_rate: f64,
    output: Vec<f64>,
}

impl Network {
    pub fn new(size: usize) -> Self {
        Self {
            input_size: size,
            layers: Vec::new(),
            learning_rate: 0.5,
            output: Vec::new(),
        }
    }

    pub fn add_layer(&mut self, size: usize) {
        let mut input = self.input_size;

        if self.layers.len() != 0 {
            input = self.layers.last().unwrap().output_size;
        }

        let layer = DenseLayer::new(input, size);
        self.layers.push(layer);
    }

    pub fn forward_pass(&mut self, input: Vec<f64>) -> Vec<f64> {
        let mut activations = input;
        let last_idx = self.layers.len() - 1;

        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.cached_input = activations.clone();

            let linear_output = Self::matrix_multiply(&activations, &layer.weights, &layer.bias);

            activations = if idx == last_idx {
                let total: f64 = linear_output.iter().map(|x| x.exp()).sum();
                linear_output.into_iter().map(|x| Self::softmax(x, total)).collect()
            } else {
                linear_output.into_iter().map(Self::re_lu).collect()
            };

            layer.cached_output = activations.clone();
        }

        self.output = activations.clone();
        activations
    }

    pub fn back_prop(&mut self, actual: &[f64]) {
        let lr = self.learning_rate;
        let num_layers = self.layers.len();

        // delta[l][i] = ∂C/∂z_l[i]
        // This is the "error signal" at each neuron BEFORE its activation function.
        // It tells us: if we nudge z a little, how much does the total cost change?
        let mut deltas: Vec<Vec<f64>> = vec![Vec::new(); num_layers];

        // --- Step 1: Compute the output layer's delta ---
        //
        // Cost function: C = Σ (output[i] - actual[i])²
        //   → ∂C/∂output[i] = 2 * (output[i] - actual[i])   (how wrong each output is)
        //
        // Softmax derivative (simplified diagonal): ∂output[i]/∂z[i] = output[i] * (1 - output[i])
        //   (how sensitive the probability is to the raw score)
        //
        // Chain rule: δ_out[i] = ∂C/∂output[i] * ∂output[i]/∂z[i]
        {
            let last = num_layers - 1;
            let output = self.output.clone();
            let mut delta = Vec::new();
            for i in 0..output.len() {
                let d_cost = 2.0 * (output[i] - actual[i]);
                let d_softmax = output[i] * (1.0 - output[i]);
                delta.push(d_cost * d_softmax);
            }
            deltas[last] = delta;
        }

        // --- Step 2: Propagate the error backwards through each hidden layer ---
        //
        // For a hidden layer l, its delta is:
        //   δ_l[i] = (Σ_k  W_{l+1}[k][i] * δ_{l+1}[k])  *  ReLU'(a_l[i])
        //
        // In plain English:
        //   - Collect all the error from the NEXT layer, weighted by how strongly
        //     this neuron contributed to each of those next-layer neurons (W^T · δ_next)
        //   - Multiply by the ReLU derivative: 1 if the neuron was active (output > 0),
        //     0 if it was "dead" (output ≤ 0 means ReLU blocked it, so no gradient flows)
        for l in (0..num_layers - 1).rev() {
            let next_weights = self.layers[l + 1].weights.clone();
            let next_delta = deltas[l + 1].clone();
            let curr_output = self.layers[l].cached_output.clone(); // a_l

            let mut delta = vec![0.0; self.layers[l].output_size];
            for i in 0..delta.len() {
                // Sum up how much error this neuron caused in the next layer
                let mut upstream_error = 0.0;
                for k in 0..next_delta.len() {
                    upstream_error += next_weights[k][i] * next_delta[k];
                }
                // Gate the error: only flow it back if ReLU was "open" for this neuron
                let relu_deriv = if curr_output[i] > 0.0 { 1.0 } else { 0.0 };
                delta[i] = upstream_error * relu_deriv;
            }
            deltas[l] = delta;
        }

        // --- Step 3: Update every weight and bias using the deltas ---
        //
        // The gradient of cost w.r.t. a weight is:
        //   ∂C/∂W_l[i][j] = δ_l[i] * cached_input[j]
        //
        // Intuition: the weight W[i][j] contributed δ_l[i] worth of error,
        // scaled by how large the input cached_input[j] was.
        //
        // Gradient descent: subtract a small step in the direction of steepest increase
        //   W[i][j] -= learning_rate * ∂C/∂W[i][j]
        //   b[i]    -= learning_rate * δ_l[i]
        for l in 0..num_layers {
            let delta = deltas[l].clone();
            let cached_input = self.layers[l].cached_input.clone();
            for i in 0..self.layers[l].output_size {
                for j in 0..self.layers[l].input_size {
                    self.layers[l].weights[i][j] -= lr * delta[i] * cached_input[j];
                }
                self.layers[l].bias[i] -= lr * delta[i];
            }
        }
    }

    pub fn cost_func(output: &[f64], actual: &[f64]) -> f64 {
        output.iter().zip(actual.iter()).map(|(o, a)| (o - a).powi(2)).sum()
    }

    fn softmax(num: f64, total: f64) -> f64 {
        num.exp() / total
    }

    fn re_lu(num: f64) -> f64 {
        num.max(0.0)
    }

    fn matrix_multiply(input: &[f64], weights: &[Vec<f64>], bias: &[f64]) -> Vec<f64> {
        let mut output: Vec<f64> = Vec::new();
        let rows: usize = weights.len();
        let cols: usize = weights[0].len();

        for i in 0..rows {
            let mut sum: f64 = bias[i];
            for j in 0..cols {
                sum += input[j] * weights[i][j];
            }
            output.push(sum);
        }

        output
    }
}
