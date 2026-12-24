// npm install @tensorflow/tfjs@4.22.0
// node verify_tfjs.cjs
// Runtime JavaScript sungguhan untuk memeriksa portabilitas ekspor model.
const fs = require('node:fs');
const path = require('node:path');
const tf = require('@tensorflow/tfjs');

function floats(file) {
  const buffer = fs.readFileSync(file);
  return new Float32Array(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
}

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();
  const root = __dirname;
  const folder = path.join(root, 'tfjs_model');
  const artifact = JSON.parse(fs.readFileSync(path.join(folder, 'model.json'), 'utf8'));
  const buffers = artifact.weightsManifest.flatMap(group => group.paths.map(p => fs.readFileSync(path.join(folder, p))));
  const binary = Buffer.concat(buffers);
  const model = await tf.loadLayersModel(tf.io.fromMemory({
    modelTopology: artifact.modelTopology,
    weightSpecs: artifact.weightsManifest.flatMap(group => group.weights),
    weightData: binary.buffer.slice(binary.byteOffset, binary.byteOffset + binary.byteLength),
  }));
  const input = tf.tensor4d(floats(path.join(root, 'reports/tfjs_input.bin')), [16, 32, 32, 3]);
  const expected = floats(path.join(root, 'reports/tfjs_expected.bin'));
  const output = model.predict(input);
  const actual = await output.data();
  let maxAbsDiff = 0;
  let matchingLabels = 0;
  for (let i = 0; i < actual.length; i++) maxAbsDiff = Math.max(maxAbsDiff, Math.abs(actual[i] - expected[i]));
  for (let row = 0; row < 16; row++) {
    let actualBest = 0, expectedBest = 0;
    for (let col = 1; col < 43; col++) {
      if (actual[row * 43 + col] > actual[row * 43 + actualBest]) actualBest = col;
      if (expected[row * 43 + col] > expected[row * 43 + expectedBest]) expectedBest = col;
    }
    if (actualBest === expectedBest) matchingLabels++;
  }
  const report = {runtime: `Node ${process.version}`, tensorflowjs: tf.version.tfjs, backend: tf.getBackend(),
    samples: 16, max_abs_diff: maxAbsDiff, matching_labels: matchingLabels, passed: maxAbsDiff < 1e-4 && matchingLabels === 16};
  fs.writeFileSync(path.join(root, 'reports/tfjs_verification.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  tf.dispose([input, output]);
  model.dispose();
  if (!report.passed) throw new Error('TFJS inference mismatch');
}
main().catch(error => {console.error(error); process.exitCode = 1;});
