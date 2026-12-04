import { useState } from 'react'
import './App.css'

type ModelSelection =
  | 'and'
  | 'or'
  | 'mlp-xor'
  | 'ann'
  | 'resnet18'
  | 'convnext'
  | 'efficientnet'
  | 'cnn'

type OperationRow = {
  x1: number
  x2: number
  output: number
}

type OperationResult = {
  operation: string
  rows: OperationRow[]
  chart_url: string
}

type XorRow = {
  x1: number
  x2: number
  expected: number
  predicted: number
}

type XorResult = {
  model: string
  accuracy: number
  rows: XorRow[]
  chart_url: string
}

type AnnEpoch = {
  epoch: number
  loss: number
  accuracy: number
}

type AnnImagePrediction = {
  image_url: string
  filename: string
  actual: string
  predicted: string
  correct: boolean
}

type ClassMetrics = {
  precision: number
  recall: number
  'f1-score': number
  support: number
}

type ClassificationSummary = {
  classes: string[]
  confusion_matrix: number[][]
  classification_report: Record<string, ClassMetrics | number>
}

type AnnResult = ClassificationSummary & {
  model: string
  train_samples: number
  test_samples: number
  test_accuracy: number
  epochs: AnnEpoch[]
  sample_predictions: AnnImagePrediction[]
  chart_urls: {
    loss: string
    accuracy: string
    confusion_matrix: string
  }
}

type VisionModelResult = ClassificationSummary & {
  model: string
  train_samples: number
  test_samples: number
  epochs: number
  test_accuracy: number
  sample_predictions: AnnImagePrediction[]
  chart_urls: {
    loss: string
    accuracy: string
    confusion_matrix: string
  }
}

type ModelResult =
  | { kind: 'operation'; data: OperationResult }
  | { kind: 'xor'; data: XorResult }
  | { kind: 'ann'; data: AnnResult }
  | { kind: 'vision'; data: VisionModelResult }

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isOperationResult(value: unknown): value is OperationResult {
  return (
    isRecord(value) &&
    typeof value.operation === 'string' &&
    typeof value.chart_url === 'string' &&
    Array.isArray(value.rows) &&
    value.rows.every(
      (row: unknown) =>
        isRecord(row) &&
        typeof row.x1 === 'number' &&
        typeof row.x2 === 'number' &&
        typeof row.output === 'number',
    )
  )
}

function isXorResult(value: unknown): value is XorResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    typeof value.accuracy === 'number' &&
    typeof value.chart_url === 'string' &&
    Array.isArray(value.rows) &&
    value.rows.every(
      (row: unknown) =>
        isRecord(row) &&
        typeof row.x1 === 'number' &&
        typeof row.x2 === 'number' &&
        typeof row.expected === 'number' &&
        typeof row.predicted === 'number',
    )
  )
}

function isClassMetrics(value: unknown): value is ClassMetrics {
  return (
    isRecord(value) &&
    typeof value.precision === 'number' &&
    typeof value.recall === 'number' &&
    typeof value['f1-score'] === 'number' &&
    typeof value.support === 'number'
  )
}

function isAnnResult(value: unknown): value is AnnResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    Array.isArray(value.classes) &&
    value.classes.every((name: unknown) => typeof name === 'string') &&
    typeof value.train_samples === 'number' &&
    typeof value.test_samples === 'number' &&
    typeof value.test_accuracy === 'number' &&
    Array.isArray(value.epochs) &&
    value.epochs.every(
      (epoch: unknown) =>
        isRecord(epoch) &&
        typeof epoch.epoch === 'number' &&
        typeof epoch.loss === 'number' &&
        typeof epoch.accuracy === 'number',
    ) &&
    Array.isArray(value.confusion_matrix) &&
    value.confusion_matrix.every(
      (row: unknown) =>
        Array.isArray(row) && row.every((cell: unknown) => typeof cell === 'number'),
    ) &&
    isRecord(value.classification_report) &&
    Object.values(value.classification_report).every(
      (metrics: unknown) =>
        typeof metrics === 'number' || isClassMetrics(metrics),
    ) &&
    isRecord(value.chart_urls) &&
    typeof value.chart_urls.loss === 'string' &&
    typeof value.chart_urls.accuracy === 'string' &&
    typeof value.chart_urls.confusion_matrix === 'string' &&
    Array.isArray(value.sample_predictions) &&
    value.sample_predictions.every(
      (sample: unknown) =>
        isRecord(sample) &&
        typeof sample.image_url === 'string' &&
        typeof sample.filename === 'string' &&
        typeof sample.actual === 'string' &&
        typeof sample.predicted === 'string' &&
        typeof sample.correct === 'boolean',
    )
  )
}

function isVisionModelResult(value: unknown): value is VisionModelResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    Array.isArray(value.classes) &&
    value.classes.every((name: unknown) => typeof name === 'string') &&
    typeof value.train_samples === 'number' &&
    typeof value.test_samples === 'number' &&
    typeof value.epochs === 'number' &&
    typeof value.test_accuracy === 'number' &&
    Array.isArray(value.sample_predictions) &&
    value.sample_predictions.every(
      (sample: unknown) =>
        isRecord(sample) &&
        typeof sample.image_url === 'string' &&
        typeof sample.filename === 'string' &&
        typeof sample.actual === 'string' &&
        typeof sample.predicted === 'string' &&
        typeof sample.correct === 'boolean',
    ) &&
    isRecord(value.chart_urls) &&
    typeof value.chart_urls.loss === 'string' &&
    typeof value.chart_urls.accuracy === 'string' &&
    typeof value.chart_urls.confusion_matrix === 'string' &&
    Array.isArray(value.confusion_matrix) &&
    value.confusion_matrix.every(
      (row: unknown) =>
        Array.isArray(row) && row.every((cell: unknown) => typeof cell === 'number'),
    ) &&
    isRecord(value.classification_report) &&
    Object.values(value.classification_report).every(
      (metrics: unknown) =>
        typeof metrics === 'number' || isClassMetrics(metrics),
    )
  )
}

type ClassificationPanelsProps = {
  classes: string[]
  confusionMatrix: number[][]
  classificationReport: Record<string, ClassMetrics | number>
}

function ClassificationPanels({
  classes,
  confusionMatrix,
  classificationReport,
}: ClassificationPanelsProps) {
  return (
    <>
      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Weather classes</h2>
          <span>{classes.length} categories</span>
        </div>
        <div className="ann-class-list">
          {classes.map((name) => (
            <span className="ann-class-tag" key={name}>
              {name}
            </span>
          ))}
        </div>
      </section>

      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Confusion matrix</h2>
          <span>Rows: actual · Columns: predicted</span>
        </div>
        <table className="result-table">
          <thead>
            <tr>
              <th scope="col">Actual</th>
              {classes.map((name) => (
                <th key={name} scope="col">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {confusionMatrix.map((row, index) => (
              <tr key={classes[index]}>
                <th scope="row">{classes[index]}</th>
                {row.map((count, columnIndex) => (
                  <td key={`${index}-${columnIndex}`}>{count}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Classification report</h2>
          <span>Test set</span>
        </div>
        <table className="result-table">
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col">Precision</th>
              <th scope="col">Recall</th>
              <th scope="col">F1 score</th>
              <th scope="col">Support</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(classificationReport)
              .filter(
                (entry): entry is [string, ClassMetrics] =>
                  isClassMetrics(entry[1]),
              )
              .map(([name, metrics]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{metrics.precision.toFixed(3)}</td>
                  <td>{metrics.recall.toFixed(3)}</td>
                  <td>{metrics['f1-score'].toFixed(3)}</td>
                  <td>{metrics.support}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </section>
    </>
  )
}

type LineChartProps = {
  title: string
  imageUrl: string
}

function LineChart({ title, imageUrl }: LineChartProps) {
  return (
    <article className="chart-card">
      <h3>{title}</h3>
      <img alt={`${title} graph`} className="generated-chart-image" src={imageUrl} />
    </article>
  )
}

function TestImagePredictions({
  samples,
}: {
  samples: AnnImagePrediction[]
}) {
  return (
    <section className="result-panel ann-images-panel">
      <div className="result-panel-heading">
        <h2>Test image predictions</h2>
        <span>Examples from the held-out dataset</span>
      </div>
      <div className="ann-image-grid">
        {samples.map((sample) => (
          <article className="ann-image-card" key={sample.image_url}>
            <img
              alt={`${sample.actual} weather example, predicted ${sample.predicted}`}
              loading="lazy"
              src={sample.image_url}
            />
            <div className="ann-image-caption">
              <span>{sample.filename}</span>
              <strong
                className={
                  sample.correct
                    ? 'prediction-correct'
                    : 'prediction-incorrect'
                }
              >
                {sample.correct ? 'Correct' : 'Incorrect'}
              </strong>
            </div>
            <p>
              Actual: {sample.actual}
              <br />
              Predicted: {sample.predicted}
            </p>
          </article>
        ))}
      </div>
    </section>
  )
}

function XorPlot({ chartUrl }: { chartUrl: string }) {
  return (
    <img
      alt="XOR input plot showing expected classes and model predictions"
      className="generated-chart-image xor-chart-image"
      src={chartUrl}
    />
  )
}

function OperationPlot({
  operation,
  chartUrl,
}: {
  operation: string
  chartUrl: string
}) {
  return (
    <img
      alt={`${operation} perceptron plot showing binary inputs and decision boundary`}
      className="generated-chart-image xor-chart-image"
      src={chartUrl}
    />
  )
}

const modelNames: Record<ModelSelection, string> = {
  and: 'AND',
  or: 'OR',
  'mlp-xor': 'MLP XOR',
  ann: 'ANN',
  resnet18: 'ResNet-18',
  convnext: 'ConvNeXt-Tiny',
  efficientnet: 'EfficientNet-B0',
  cnn: 'CNN',
}

const modelCategories: Record<ModelSelection, string> = {
  and: 'Perceptron',
  or: 'Perceptron',
  'mlp-xor': 'Neural Networks',
  ann: 'Neural Networks',
  resnet18: 'Neural Networks',
  convnext: 'Neural Networks',
  efficientnet: 'Neural Networks',
  cnn: 'Neural Networks',
}

function App() {
  const [isModelOpen, setIsModelOpen] = useState(true)
  const [isNeuralNetworksOpen, setIsNeuralNetworksOpen] = useState(false)
  const [selectedModel, setSelectedModel] = useState<ModelSelection | null>(
    null,
  )
  const [result, setResult] = useState<ModelResult | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function showModel(model: ModelSelection) {
    setSelectedModel(model)
    setResult(null)
    setError(null)
    setIsLoading(true)

    try {
      const endpoints: Record<ModelSelection, string> = {
        and: '/api/perceptron/and',
        or: '/api/perceptron/or',
        'mlp-xor': '/api/mlp-xor',
        ann: '/api/ann',
        resnet18: '/api/resnet18',
        convnext: '/api/convnext',
        efficientnet: '/api/efficientnet',
        cnn: '/api/cnn',
      }
      const response = await fetch(endpoints[model])
      const payload: unknown = await response.json()

      if (!response.ok) {
        const message =
          isRecord(payload) && typeof payload.error === 'string'
            ? payload.error
            : `Request failed with HTTP ${response.status}`
        throw new Error(message)
      }

      if (model === 'and' || model === 'or') {
        if (!isOperationResult(payload)) {
          throw new Error('The server returned an invalid model result')
        }
        setResult({ kind: 'operation', data: payload })
      } else if (model === 'mlp-xor') {
        if (!isXorResult(payload)) {
          throw new Error('The server returned an invalid MLP XOR result')
        }
        setResult({ kind: 'xor', data: payload })
      } else if (model === 'ann') {
        if (!isAnnResult(payload)) {
          throw new Error('The server returned an invalid ANN result')
        }
        setResult({ kind: 'ann', data: payload })
      } else {
        if (!isVisionModelResult(payload)) {
          throw new Error('The server returned an invalid vision model result')
        }
        setResult({ kind: 'vision', data: payload })
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'Unable to load the model result',
      )
    } finally {
      setIsLoading(false)
    }
  }

  function showHome() {
    setSelectedModel(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <a className="brand" href="#home">
          <span aria-hidden="true" className="brand-icon">
            M
          </span>
          Models
        </a>

        <nav aria-label="Main navigation" className="sidebar-nav">
          <button
            aria-current={selectedModel === null ? 'page' : undefined}
            className={`sidebar-link home-link${selectedModel === null ? ' active' : ''}`}
            onClick={showHome}
            type="button"
          >
            <span aria-hidden="true" className="sidebar-icon">
              ⌂
            </span>
            <span>Home</span>
          </button>
          <button
            aria-expanded={isModelOpen}
            className={`sidebar-link parent-link${isModelOpen ? ' expanded' : ''}`}
            onClick={() => setIsModelOpen((open) => !open)}
            type="button"
          >
            <span aria-hidden="true" className="sidebar-icon">
              ◉
            </span>
            <span>Perceptron</span>
            <span aria-hidden="true" className="dropdown-chevron">
              {isModelOpen ? '⌄' : '›'}
            </span>
          </button>

          {isModelOpen && (
            <div className="submenu">
              <button
                aria-current={selectedModel === 'and' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'and' ? ' active' : ''}`}
                onClick={() => showModel('and')}
                type="button"
              >
                AND operation
              </button>
              <button
                aria-current={selectedModel === 'or' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'or' ? ' active' : ''}`}
                onClick={() => showModel('or')}
                type="button"
              >
                OR operation
              </button>
            </div>
          )}

          <button
            aria-expanded={isNeuralNetworksOpen}
            className={`sidebar-link parent-link${isNeuralNetworksOpen ? ' expanded' : ''}`}
            onClick={() => setIsNeuralNetworksOpen((open) => !open)}
            type="button"
          >
            <span aria-hidden="true" className="sidebar-icon">
              ◉
            </span>
            <span>Neural Networks</span>
            <span aria-hidden="true" className="dropdown-chevron">
              {isNeuralNetworksOpen ? '⌄' : '›'}
            </span>
          </button>

          {isNeuralNetworksOpen && (
            <div className="submenu">
              <button
                aria-current={selectedModel === 'mlp-xor' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'mlp-xor' ? ' active' : ''}`}
                onClick={() => showModel('mlp-xor')}
                type="button"
              >
                MLP XOR
              </button>
              <button
                aria-current={selectedModel === 'ann' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'ann' ? ' active' : ''}`}
                onClick={() => showModel('ann')}
                type="button"
              >
                ANN
              </button>
              <button
                aria-current={selectedModel === 'resnet18' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'resnet18' ? ' active' : ''}`}
                onClick={() => showModel('resnet18')}
                type="button"
              >
                ResNet-18
              </button>
              <button
                aria-current={selectedModel === 'convnext' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'convnext' ? ' active' : ''}`}
                onClick={() => showModel('convnext')}
                type="button"
              >
                ConvNeXt-Tiny
              </button>
              <button
                aria-current={selectedModel === 'efficientnet' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'efficientnet' ? ' active' : ''}`}
                onClick={() => showModel('efficientnet')}
                type="button"
              >
                EfficientNet-B0
              </button>
              <button
                aria-current={selectedModel === 'cnn' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'cnn' ? ' active' : ''}`}
                onClick={() => showModel('cnn')}
                type="button"
              >
                CNN
              </button>
            </div>
          )}
        </nav>
      </aside>

      <main className="content" id="home">
        <header className="content-header">
          <span className="breadcrumb">
            {selectedModel
              ? `Home / ${modelCategories[selectedModel]} / ${modelNames[selectedModel]}`
              : 'Home'}
          </span>
        </header>

        <section aria-live="polite" className="operation-content">
          {!selectedModel && (
            <div className="empty-state">
              <span aria-hidden="true" className="empty-icon">
                ◉
              </span>
              <h1>Home</h1>
              <p>Choose a model from the sidebar to see its results.</p>
            </div>
          )}

          {selectedModel && (
            <>
              <div className="operation-heading">
                <p className="eyebrow">MODEL RESULTS</p>
                <h1>{modelNames[selectedModel]}</h1>
                <p>Results generated by the selected model.</p>
              </div>

              {isLoading && <p className="status-message">Running model…</p>}

              {error && (
                <p className="error-message" role="alert">
                  {error}. Start the Flask server with{' '}
                  <code>python -m models.app</code> and try again.
                </p>
              )}

              {result?.kind === 'operation' && (
                <>
                  <section className="result-panel plot-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.operation} input plot</h2>
                      <span>Decision boundary</span>
                    </div>
                    <div className="plot-content">
                      <OperationPlot
                        operation={result.data.operation}
                        chartUrl={result.data.chart_url}
                      />
                      <div className="plot-legend">
                        <span><i className="legend-dot class-zero" />Output 0</span>
                        <span><i className="legend-dot class-one" />Output 1</span>
                      </div>
                    </div>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.operation} truth table</h2>
                      <span>2 binary inputs</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Input x₁</th>
                          <th scope="col">Input x₂</th>
                          <th scope="col">Output</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.rows.map((row) => (
                          <tr key={`${row.x1}-${row.x2}`}>
                            <td>{row.x1}</td>
                            <td>{row.x2}</td>
                            <td>
                              <span
                                className={`output-value${row.output === 1 ? ' on' : ''}`}
                              >
                                {row.output}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </>
              )}

              {result?.kind === 'xor' && (
                <>
                  <section className="result-panel plot-panel">
                    <div className="result-panel-heading">
                      <h2>XOR input plot</h2>
                      <span>
                        Accuracy: {(result.data.accuracy * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="plot-content">
                      <XorPlot chartUrl={result.data.chart_url} />
                      <div className="plot-legend">
                        <span><i className="legend-dot class-zero" />Expected class 0</span>
                        <span><i className="legend-dot class-one" />Expected class 1</span>
                        <span><i className="legend-dot incorrect-ring" />Incorrect prediction</span>
                      </div>
                    </div>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>XOR predictions</h2>
                      <span>Generated truth-table samples</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Input x₁</th>
                          <th scope="col">Input x₂</th>
                          <th scope="col">Expected</th>
                          <th scope="col">Predicted</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.rows.map((row) => (
                          <tr key={`${row.x1}-${row.x2}`}>
                            <td>{row.x1}</td>
                            <td>{row.x2}</td>
                            <td>{row.expected}</td>
                            <td>
                              <span
                                className={`output-value${row.expected === row.predicted ? ' on' : ''}`}
                              >
                                {row.predicted}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </>
              )}

              {result?.kind === 'ann' && (
                <>
                  <section className="ann-summary">
                    <article>
                      <span>TEST ACCURACY</span>
                      <strong>
                        {(result.data.test_accuracy * 100).toFixed(1)}%
                      </strong>
                    </article>
                    <article>
                      <span>TRAINING IMAGES</span>
                      <strong>{result.data.train_samples}</strong>
                    </article>
                    <article>
                      <span>TEST IMAGES</span>
                      <strong>{result.data.test_samples}</strong>
                    </article>
                  </section>

                  <section aria-label="ANN classes" className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Weather classes</h2>
                      <span>{result.data.classes.length} categories</span>
                    </div>
                    <div className="ann-class-list">
                      {result.data.classes.map((name) => (
                        <span className="ann-class-tag" key={name}>
                          {name}
                        </span>
                      ))}
                    </div>
                  </section>

                  <section aria-label="ANN training graphs" className="chart-grid">
                    <LineChart
                      imageUrl={result.data.chart_urls.loss}
                      title="Training loss"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.accuracy}
                      title="Training accuracy"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.confusion_matrix}
                      title="Confusion matrix"
                    />
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Training results</h2>
                      <span>{result.data.epochs.length} epochs</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Epoch</th>
                          <th scope="col">Loss</th>
                          <th scope="col">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.epochs.map((epoch) => (
                          <tr key={epoch.epoch}>
                            <td>{epoch.epoch}</td>
                            <td>{epoch.loss.toFixed(4)}</td>
                            <td>{(epoch.accuracy * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Confusion matrix</h2>
                      <span>Rows: actual · Columns: predicted</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Actual</th>
                          {result.data.classes.map((name) => (
                            <th key={name} scope="col">
                              {name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.confusion_matrix.map((row, index) => (
                          <tr key={result.data.classes[index]}>
                            <th scope="row">{result.data.classes[index]}</th>
                            {row.map((count, columnIndex) => (
                              <td key={`${index}-${columnIndex}`}>{count}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Classification report</h2>
                      <span>Test set</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Class</th>
                          <th scope="col">Precision</th>
                          <th scope="col">Recall</th>
                          <th scope="col">F1 score</th>
                          <th scope="col">Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(result.data.classification_report)
                          .filter(
                            (entry): entry is [string, ClassMetrics] =>
                              isClassMetrics(entry[1]),
                          )
                          .map(([name, metrics]) => (
                            <tr key={name}>
                              <td>{name}</td>
                              <td>{metrics.precision.toFixed(3)}</td>
                              <td>{metrics.recall.toFixed(3)}</td>
                              <td>{metrics['f1-score'].toFixed(3)}</td>
                              <td>{metrics.support}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </section>

                  <TestImagePredictions
                    samples={result.data.sample_predictions}
                  />
                </>
              )}

              {result?.kind === 'vision' && (
                <>
                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.model} evaluation</h2>
                      <span>{result.data.epochs} training epochs</span>
                    </div>
                  </section>

                  <section className="ann-summary">
                    <article>
                      <span>TEST ACCURACY</span>
                      <strong>
                        {(result.data.test_accuracy * 100).toFixed(1)}%
                      </strong>
                    </article>
                    <article>
                      <span>TRAINING IMAGES</span>
                      <strong>{result.data.train_samples}</strong>
                    </article>
                    <article>
                      <span>TEST IMAGES</span>
                      <strong>{result.data.test_samples}</strong>
                    </article>
                  </section>

                  <section
                    aria-label={`${result.data.model} training graphs`}
                    className="chart-grid"
                  >
                    <LineChart
                      imageUrl={result.data.chart_urls.loss}
                      title="Training loss"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.accuracy}
                      title="Training accuracy"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.confusion_matrix}
                      title="Confusion matrix"
                    />
                  </section>

                  <ClassificationPanels
                    classes={result.data.classes}
                    confusionMatrix={result.data.confusion_matrix}
                    classificationReport={result.data.classification_report}
                  />
                  <TestImagePredictions
                    samples={result.data.sample_predictions}
                  />
                </>
              )}
            </>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
