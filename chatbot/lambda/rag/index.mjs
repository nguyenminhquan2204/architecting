// Miracle RAG chatbot — manual RAG handler for API Gateway HTTP API (AWS_PROXY).
//
// Flow per request:
//   1. Validate { message, modelId } against a server-side model allowlist.
//   2. Retrieve top-K grounded chunks + similarity scores from the Bedrock KB via the
//      bedrock-agent-runtime Retrieve API. The KB type is detected automatically
//      (GetKnowledgeBase, cached per Lambda container):
//        VECTOR  — "Knowledge Base with vector store" (e.g. Cohere + S3 Vectors, legacy
//                  path in this repo) → retrievalConfiguration.vectorSearchConfiguration
//        MANAGED — "Managed Knowledge Base" (current console default)
//                  → retrievalConfiguration.managedSearchConfiguration
//   3. Build a grounded prompt and call Bedrock Runtime Converse with the chosen model.
//   4. Return answer + metrics: token usage, latency, tokens/sec, estimated cost,
//      retrieved chunk count, and top similarity scores.
//
// Env vars:
//   KNOWLEDGE_BASE_ID (required) — the Bedrock KB id.
//   TOP_K             (optional) — number of chunks to retrieve (default 4).
//   ALLOWED_ORIGIN    (optional) — CORS Access-Control-Allow-Origin (default '*').
//
// Region is read from AWS_REGION (set automatically by Lambda).

import {
  BedrockAgentClient,
  GetKnowledgeBaseCommand,
} from '@aws-sdk/client-bedrock-agent';
import {
  BedrockAgentRuntimeClient,
  RetrieveCommand,
} from '@aws-sdk/client-bedrock-agent-runtime';
import {
  BedrockRuntimeClient,
  ConverseCommand,
} from '@aws-sdk/client-bedrock-runtime';

const REGION = process.env.AWS_REGION || 'ap-southeast-1';
const KNOWLEDGE_BASE_ID = process.env.KNOWLEDGE_BASE_ID;
const TOP_K = Number.parseInt(process.env.TOP_K || '4', 10);
const ALLOWED_ORIGIN = process.env.ALLOWED_ORIGIN || '*';

const agentBuildClient = new BedrockAgentClient({ region: REGION });
const agentClient = new BedrockAgentRuntimeClient({ region: REGION });
const runtimeClient = new BedrockRuntimeClient({ region: REGION });

// Server-side allowlist. Keys are the modelId the frontend may request.
// All three models are reached from ap-southeast-1 through GLOBAL cross-Region
// inference profiles only (no In-Region or APAC Geo profile exists for them), so
// requests may be processed outside APAC. See the Bedrock model cards:
//   https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
//   https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
//   https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
// Serverless models are auto-enabled per Region (no "Model access" page). Claude models
// auto-subscribe via AWS Marketplace on first invoke, which requires the Marketplace
// actions on the Lambda role (granted in deploy-lambda.sh). Claude 5.5 needs no
// Anthropic First-Time-Use form.
//
// Per-model request settings:
//   inferenceConfig              — passed to Converse as-is.
//   additionalModelRequestFields — model-specific fields (thinking / effort).
// Claude 5.5 models run adaptive thinking by default and bill thinking tokens as output,
// so thinking is kept to the minimum each model allows, and temperature is omitted.
// Ergo-1.0 always reasons; its docs recommend a token budget of at least 8192.
//
// Prices are USD per 1,000 tokens (Standard tier, Global CRIS). null = unknown, and
// estimatedCostUsd is then returned as null.
const MODELS = {
  'global.amazon.ergo-1.0': {
    label: 'Amazon Ergo-1.0',
    pricePer1kInput: 0.001, // $1.00 / 1M input tokens (Global CRIS)
    pricePer1kOutput: 0.003, // $3.00 / 1M output tokens (Global CRIS)
    inferenceConfig: { maxTokens: 8192 },
  },
  'global.anthropic.claude-haiku-5-5': {
    label: 'Claude Haiku 5.5',
    // TODO: set from https://aws.amazon.com/bedrock/pricing/ (Anthropic, Global CRIS).
    pricePer1kInput: 0.001, // $1.00 / 1M input tokens (Global CRIS)
    pricePer1kOutput: 0.005, // $5.00 / 1M output tokens (Global CRIS)
    inferenceConfig: { maxTokens: 512 },
    // Haiku 5.5 allows turning thinking off (at effort high or below).
    additionalModelRequestFields: { thinking: { type: 'disabled' } },
  },
  'global.anthropic.claude-sonnet-5-5': {
    label: 'Claude Sonnet 5.5',
    // TODO: set from https://aws.amazon.com/bedrock/pricing/ (Anthropic, Global CRIS).
    pricePer1kInput: 0.003, // $3.00 / 1M input tokens (Global CRIS)
    pricePer1kOutput: 0.015, // $15.00 / 1M output tokens (Global CRIS)
    inferenceConfig: { maxTokens: 512 },
    // Sonnet 5.5 rejects thinking.type "disabled"; "between_tools" is its lowest
    // setting and turns off up-front thinking at effort low/medium/high.
    additionalModelRequestFields: {
      thinking: { type: 'between_tools' },
      output_config: { effort: 'low' },
    },
  },
};

const DEFAULT_MODEL_ID = 'global.amazon.ergo-1.0';

// Retrieve settings per KB type. Other types (KENDRA, SQL) are not supported here.
const SEARCH_CONFIG_KEY = {
  VECTOR: 'vectorSearchConfiguration',
  MANAGED: 'managedSearchConfiguration',
};

// Cached across warm invocations. Cleared on failure so the next request retries.
let kbTypePromise;

const getKnowledgeBaseType = () => {
  kbTypePromise ??= agentBuildClient
    .send(new GetKnowledgeBaseCommand({ knowledgeBaseId: KNOWLEDGE_BASE_ID }))
    .then((resp) => {
      const type = resp.knowledgeBase?.knowledgeBaseConfiguration?.type;
      if (!SEARCH_CONFIG_KEY[type]) {
        throw new Error(
          `Unsupported knowledge base type "${type}" for KB ${KNOWLEDGE_BASE_ID}; ` +
            'expected VECTOR or MANAGED'
        );
      }
      return type;
    })
    .catch((err) => {
      kbTypePromise = undefined;
      throw err;
    });
  return kbTypePromise;
};

const corsHeaders = {
  'Content-Type': 'application/json',
  'Access-Control-Allow-Origin': ALLOWED_ORIGIN,
  'Access-Control-Allow-Headers': 'content-type',
  'Access-Control-Allow-Methods': 'POST,OPTIONS',
};

const respond = (statusCode, body) => ({
  statusCode,
  headers: corsHeaders,
  body: JSON.stringify(body),
});

export const handler = async (event) => {
  // CORS preflight (HTTP API can also answer this via its own CORS config).
  const method =
    event?.requestContext?.http?.method || event?.httpMethod || 'POST';
  if (method === 'OPTIONS') {
    return { statusCode: 204, headers: corsHeaders, body: '' };
  }

  if (!KNOWLEDGE_BASE_ID) {
    return respond(500, { error: 'KNOWLEDGE_BASE_ID env var is not set' });
  }

  // Parse body (HTTP API may base64-encode it).
  let body;
  try {
    const raw = event?.isBase64Encoded
      ? Buffer.from(event.body, 'base64').toString('utf8')
      : event.body;
    body = typeof raw === 'string' ? JSON.parse(raw) : raw || {};
  } catch {
    return respond(400, { error: 'Invalid JSON body' });
  }

  const message = (body.message || '').trim();
  const modelId = body.modelId || DEFAULT_MODEL_ID;

  if (!message) {
    return respond(400, { error: 'Field "message" is required' });
  }
  const model = MODELS[modelId];
  if (!model) {
    return respond(400, {
      error: `Unsupported modelId "${modelId}"`,
      allowedModels: Object.keys(MODELS),
    });
  }

  const startedAt = Date.now();

  try {
    // 1. Retrieve grounded chunks + similarity scores, using the search config that
    //    matches the KB type.
    const knowledgeBaseType = await getKnowledgeBaseType();
    const retrieveResp = await agentClient.send(
      new RetrieveCommand({
        knowledgeBaseId: KNOWLEDGE_BASE_ID,
        retrievalQuery: { text: message },
        retrievalConfiguration: {
          [SEARCH_CONFIG_KEY[knowledgeBaseType]]: { numberOfResults: TOP_K },
        },
      })
    );

    const results = retrieveResp.retrievalResults || [];
    const retrieval = results.map((r) => ({
      uri: r.location?.s3Location?.uri || r.location?.type || 'unknown',
      score: typeof r.score === 'number' ? Number(r.score.toFixed(4)) : null,
    }));

    const context = results
      .map((r, i) => `[Chunk ${i + 1}]\n${r.content?.text ?? ''}`)
      .join('\n\n');

    // 2. Build the grounded prompt and call Converse with the selected model.
    const systemPrompt =
      'You are the Miracle Technologies assistant. Answer the user question using ' +
      'ONLY the provided context. If the context does not contain the answer, say you ' +
      "don't have that information. Be concise and factual.";

    const userContent =
      `Context:\n${context || '(no relevant context found)'}\n\n` +
      `Question: ${message}`;

    const genStart = Date.now();
    const converseResp = await runtimeClient.send(
      new ConverseCommand({
        modelId,
        system: [{ text: systemPrompt }],
        messages: [{ role: 'user', content: [{ text: userContent }] }],
        inferenceConfig: model.inferenceConfig,
        ...(model.additionalModelRequestFields && {
          additionalModelRequestFields: model.additionalModelRequestFields,
        }),
      })
    );
    const genMs = Date.now() - genStart;

    // Keep only text blocks; reasoning blocks (reasoningContent) are not part of the answer.
    const answer =
      converseResp.output?.message?.content
        ?.filter((c) => typeof c.text === 'string')
        .map((c) => c.text)
        .join('') ?? '';

    const usage = converseResp.usage || {};
    const inputTokens = usage.inputTokens ?? 0;
    const outputTokens = usage.outputTokens ?? 0;
    const totalTokens = usage.totalTokens ?? inputTokens + outputTokens;

    // 3. Metrics.
    const latencyMs = Date.now() - startedAt;
    const tokensPerSecond =
      genMs > 0 ? Number(((outputTokens / genMs) * 1000).toFixed(1)) : 0;
    // outputTokens includes any reasoning tokens, which are billed as output.
    const hasPrice =
      typeof model.pricePer1kInput === 'number' &&
      typeof model.pricePer1kOutput === 'number';
    const estimatedCostUsd = hasPrice
      ? Number(
          (
            (inputTokens / 1000) * model.pricePer1kInput +
            (outputTokens / 1000) * model.pricePer1kOutput
          ).toFixed(6)
        )
      : null;

    return respond(200, {
      answer,
      modelId,
      modelLabel: model.label,
      region: REGION,
      knowledgeBaseType,
      usage: { inputTokens, outputTokens, totalTokens },
      latencyMs,
      tokensPerSecond,
      retrieval,
      retrievedChunks: retrieval.length,
      estimatedCostUsd,
    });
  } catch (err) {
    console.error('RAG handler error:', err);
    return respond(500, { error: err.message || 'Internal error' });
  }
};
