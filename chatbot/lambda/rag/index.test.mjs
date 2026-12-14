// Unit tests for the RAG handler. Uses Node's built-in test runner and mocks the
// AWS SDK clients so no network/credentials are needed.
//
// Run: node --test   (from chatbot/lambda/rag)

import { test } from 'node:test';
import assert from 'node:assert/strict';

process.env.KNOWLEDGE_BASE_ID = 'TESTKB123';
process.env.AWS_REGION = 'ap-southeast-1';

// --- Mock the AWS SDK modules BEFORE importing the handler. ---
import { mock } from 'node:test';

const retrieveResult = {
  retrievalResults: [
    {
      content: { text: 'Miracle offers MiracleConnect and MiracleFlow.' },
      location: { s3Location: { uri: 's3://miracle-kb-data-1/miracle-profile.md' } },
      score: 0.7234,
    },
    {
      content: { text: 'MiracleVault is a secure data exchange.' },
      location: { s3Location: { uri: 's3://miracle-kb-data-1/miracle-profile.md' } },
      score: 0.6611,
    },
  ],
};

const converseResult = {
  output: {
    message: {
      content: [
        // Reasoning block (no text field) must be excluded from the answer.
        { reasoningContent: { reasoningText: { text: 'thinking...' } } },
        { text: 'Miracle offers several products.' },
      ],
    },
  },
  usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 },
};

// Records the input of every ConverseCommand / RetrieveCommand the handler sends.
const converseCalls = [];
const retrieveCalls = [];

// KB type returned by the mocked GetKnowledgeBase, and how often it was called.
const kbState = { type: 'VECTOR', calls: 0, fail: false };

mock.module('@aws-sdk/client-bedrock-agent', {
  namedExports: {
    BedrockAgentClient: class {
      async send() {
        kbState.calls += 1;
        if (kbState.fail) throw new Error('AccessDeniedException: GetKnowledgeBase');
        return { knowledgeBase: { knowledgeBaseConfiguration: { type: kbState.type } } };
      }
    },
    GetKnowledgeBaseCommand: class {
      constructor(input) {
        this.input = input;
      }
    },
  },
});

// Intercept the SDK clients via module mocking.
mock.module('@aws-sdk/client-bedrock-agent-runtime', {
  namedExports: {
    BedrockAgentRuntimeClient: class {
      async send(command) {
        retrieveCalls.push(command.input);
        return retrieveResult;
      }
    },
    RetrieveCommand: class {
      constructor(input) {
        this.input = input;
      }
    },
  },
});

mock.module('@aws-sdk/client-bedrock-runtime', {
  namedExports: {
    BedrockRuntimeClient: class {
      async send(command) {
        converseCalls.push(command.input);
        return converseResult;
      }
    },
    ConverseCommand: class {
      constructor(input) {
        this.input = input;
      }
    },
  },
});

const { handler } = await import('./index.mjs');

const chat = (modelId) =>
  handler({
    requestContext: { http: { method: 'POST' } },
    body: JSON.stringify({
      message: 'What products does Miracle offer?',
      ...(modelId && { modelId }),
    }),
  });

test('returns answer and full metrics for a valid request', async () => {
  const res = await chat('global.amazon.ergo-1.0');
  assert.equal(res.statusCode, 200);

  const payload = JSON.parse(res.body);
  assert.equal(payload.answer, 'Miracle offers several products.');
  assert.equal(payload.modelId, 'global.amazon.ergo-1.0');
  assert.equal(payload.modelLabel, 'Amazon Ergo-1.0');
  assert.equal(payload.region, 'ap-southeast-1');

  // usage
  assert.equal(payload.usage.inputTokens, 100);
  assert.equal(payload.usage.outputTokens, 20);
  assert.equal(payload.usage.totalTokens, 120);

  // retrieval
  assert.equal(payload.retrievedChunks, 2);
  assert.equal(payload.retrieval[0].score, 0.7234);
  assert.ok(payload.retrieval[0].uri.includes('miracle-profile.md'));

  // derived metrics present
  assert.ok(typeof payload.latencyMs === 'number');
  assert.ok(typeof payload.tokensPerSecond === 'number');
  assert.ok(typeof payload.estimatedCostUsd === 'number');

  // cost = 100/1000*0.001 + 20/1000*0.003 = 0.0001 + 0.00006 = 0.00016
  assert.equal(payload.estimatedCostUsd, 0.00016);

  // CORS header
  assert.equal(res.headers['Access-Control-Allow-Origin'], '*');
});

test('defaults to Amazon Ergo-1.0 when modelId is omitted', async () => {
  const res = await chat();
  assert.equal(res.statusCode, 200);
  assert.equal(JSON.parse(res.body).modelId, 'global.amazon.ergo-1.0');
});

test('Ergo-1.0 gets an 8192-token budget and no thinking fields', async () => {
  converseCalls.length = 0;
  await chat('global.amazon.ergo-1.0');
  const input = converseCalls[0];
  assert.equal(input.modelId, 'global.amazon.ergo-1.0');
  assert.deepEqual(input.inferenceConfig, { maxTokens: 8192 });
  assert.equal(input.additionalModelRequestFields, undefined);
});

test('Claude Haiku 5.5 disables thinking and sends no temperature', async () => {
  converseCalls.length = 0;
  await chat('global.anthropic.claude-haiku-5-5');
  const input = converseCalls[0];
  assert.deepEqual(input.inferenceConfig, { maxTokens: 512 });
  assert.deepEqual(input.additionalModelRequestFields, {
    thinking: { type: 'disabled' },
  });
});

test('Claude Sonnet 5.5 uses between_tools thinking at low effort', async () => {
  converseCalls.length = 0;
  await chat('global.anthropic.claude-sonnet-5-5');
  const input = converseCalls[0];
  assert.deepEqual(input.inferenceConfig, { maxTokens: 512 });
  assert.deepEqual(input.additionalModelRequestFields, {
    thinking: { type: 'between_tools' },
    output_config: { effort: 'low' },
  });
});

test('computes Claude Sonnet 5.5 cost from its price table', async () => {
  const res = await chat('global.anthropic.claude-sonnet-5-5');
  assert.equal(res.statusCode, 200);
  // cost = 100/1000*0.003 + 20/1000*0.015 = 0.0003 + 0.0003 = 0.0006
  assert.equal(JSON.parse(res.body).estimatedCostUsd, 0.0006);
});

test('rejects retired model IDs', async () => {
  const res = await chat('apac.amazon.nova-lite-v1:0');
  assert.equal(res.statusCode, 400);
  assert.deepEqual(JSON.parse(res.body).allowedModels, [
    'global.amazon.ergo-1.0',
    'global.anthropic.claude-haiku-5-5',
    'global.anthropic.claude-sonnet-5-5',
  ]);
});

// Each query string gives a fresh module instance, so the KB-type cache starts empty.
const freshHandler = async (tag) => (await import(`./index.mjs?${tag}`)).handler;
const ask = (h) => h({ body: JSON.stringify({ message: 'hi' }) });

test('VECTOR knowledge base uses vectorSearchConfiguration', async () => {
  Object.assign(kbState, { type: 'VECTOR', calls: 0, fail: false });
  retrieveCalls.length = 0;
  const h = await freshHandler('vector');
  const res = await ask(h);
  assert.equal(res.statusCode, 200);
  assert.equal(JSON.parse(res.body).knowledgeBaseType, 'VECTOR');
  assert.deepEqual(retrieveCalls[0].retrievalConfiguration, {
    vectorSearchConfiguration: { numberOfResults: 4 },
  });
});

test('MANAGED knowledge base uses managedSearchConfiguration', async () => {
  Object.assign(kbState, { type: 'MANAGED', calls: 0, fail: false });
  retrieveCalls.length = 0;
  const h = await freshHandler('managed');
  const res = await ask(h);
  assert.equal(res.statusCode, 200);
  assert.equal(JSON.parse(res.body).knowledgeBaseType, 'MANAGED');
  assert.deepEqual(retrieveCalls[0].retrievalConfiguration, {
    managedSearchConfiguration: { numberOfResults: 4 },
  });
});

test('KB type is looked up once and cached across invocations', async () => {
  Object.assign(kbState, { type: 'MANAGED', calls: 0, fail: false });
  const h = await freshHandler('cache');
  await ask(h);
  await ask(h);
  assert.equal(kbState.calls, 1);
});

test('failed KB type lookup returns 500 and is retried on the next request', async () => {
  Object.assign(kbState, { type: 'MANAGED', calls: 0, fail: true });
  const h = await freshHandler('retry');
  const res = await ask(h);
  assert.equal(res.statusCode, 500);
  assert.match(JSON.parse(res.body).error, /GetKnowledgeBase/);

  kbState.fail = false;
  const res2 = await ask(h);
  assert.equal(res2.statusCode, 200);
  assert.equal(kbState.calls, 2);
});

test('unsupported KB type returns a clear 500 error', async () => {
  Object.assign(kbState, { type: 'KENDRA', calls: 0, fail: false });
  const h = await freshHandler('kendra');
  const res = await ask(h);
  assert.equal(res.statusCode, 500);
  assert.match(JSON.parse(res.body).error, /Unsupported knowledge base type "KENDRA"/);
});

test('rejects an empty message', async () => {
  const res = await handler({ body: JSON.stringify({ modelId: 'global.amazon.ergo-1.0' }) });
  assert.equal(res.statusCode, 400);
  assert.match(JSON.parse(res.body).error, /message/);
});

test('rejects a model not on the allowlist', async () => {
  const res = await handler({
    body: JSON.stringify({ message: 'hi', modelId: 'evil.model:0' }),
  });
  assert.equal(res.statusCode, 400);
  const payload = JSON.parse(res.body);
  assert.match(payload.error, /Unsupported modelId/);
  assert.ok(Array.isArray(payload.allowedModels));
});

test('handles CORS preflight (OPTIONS)', async () => {
  const res = await handler({ requestContext: { http: { method: 'OPTIONS' } } });
  assert.equal(res.statusCode, 204);
});

test('rejects invalid JSON body', async () => {
  const res = await handler({ body: '{not json' });
  assert.equal(res.statusCode, 400);
  assert.match(JSON.parse(res.body).error, /Invalid JSON/);
});
