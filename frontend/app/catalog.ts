import schema from "./operations.json";

export type Field = {
  name:string; location:string; type:string; required:boolean;
  minimum?:number; maximum?:number; minLength?:number; maxLength?:number;
  format?:string; description?:string; default?:string|number; enum?:(string|number)[];
  items?:{type:string}; minItems?:number; maxItems?:number;
};
export type Operation = {path:string; method:string; role:string; fields:Field[]};
export const operations:Operation[] = schema;

const sections: Record<string,Record<string,string>> = {
  "Data imports":{
    "/v1/ingestion/orders":"Import orders",
    "/v1/ingestion/runs/{run_id}":"View import report",
    "/v1/features/customers":"Explore customer features"
  },
  "Revenue & demand":{
    "/v1/insights/revenue-trend":"Explore revenue",
    "/v1/insights/forecast":"Forecast revenue",
    "/v1/insights/anomalies/daily-revenue":"Find unusual revenue",
    "/v1/neural/demand/forecast":"Forecast demand",
    "/v1/neural/anomalous-orders":"Find unusual orders",
    "/v1/neural/demand/train":"Train demand model"
  },
  "Customers":{
    "/v1/insights/segments":"Group customers",
    "/v1/insights/churn/scores":"Review churn risk",
    "/v1/insights/recommendations/{customer_id}":"Recommend products",
    "/v1/insights/churn/train":"Train churn model"
  },
  "Support tickets":{
    "/v1/text/tickets/analyse":"Analyse a ticket",
    "/v1/text/tickets":"Create a ticket",
    "/v1/genai/extract-ticket":"Extract ticket details",
    "/v1/text/topics":"Discover topics",
    "/v1/text/tickets/train":"Train ticket classifier"
  },
  "AI assistant":{
    "/v1/genai/ask":"Ask about your data",
    "/v1/genai/summarise":"Summarise text",
    "/v1/genai/summarise/stream":"Stream a summary",
    "/v1/genai/usage":"Review token usage",
    "/v1/llm/generate":"Generate text",
    "/v1/llm/pretrain":"Pretrain language model"
  },
  "Knowledge base":{
    "/v1/rag/library":"Documents",
    "/v1/rag/answer":"Ask your documents",
    "/v1/rag/search":"Search documents",
    "/v1/rag/documents":"Add a document",
    "/v1/rag/eval":"Evaluate retrieval"
  },
  "Vision & audio":{
    "/v1/vision/inspect":"Inspect a bearing",
    "/v1/vision/ocr":"Read a serial label",
    "/v1/audio/transcribe":"Transcribe audio",
    "/v1/audio/synthesize":"Synthesise speech",
    "/v1/vision/train":"Train vision model",
    "/v1/audio/train":"Train speech model"
  },
  "Agents":{
    "/v1/agents/runs":"Start an agent",
    "/v1/agents/runs/{run_id}":"Inspect agent run",
    "/v1/agents/runs/{run_id}/approval":"Review agent decision",
    "/v1/agents/eval":"Evaluate agents",
    "/mcp":"Send MCP request"
  },
  "Experiments":{
    "/v1/rl/experiments":"Create experiment",
    "/v1/rl/experiments/{name}":"View experiment",
    "/v1/rl/experiments/{name}/assign":"Assign an arm",
    "/v1/rl/experiments/{name}/reward":"Record reward",
    "/v1/rl/bandits/simulate":"Simulate bandits",
    "/v1/rl/inventory/recommend":"Recommend stock order",
    "/v1/rl/inventory/train":"Train inventory policy"
  },
  "Model operations":{
    "/v1/mlops/registry":"Browse model registry",
    "/v1/mlops/registry/{name}/{version}":"Register model version",
    "/v1/mlops/registry/{name}/{version}/promote":"Change model stage",
    "/v1/mlops/registry/{name}/rollback":"Roll back model",
    "/v1/mlops/churn/drift":"Check churn drift",
    "/v1/mlops/vision/export":"Export vision model"
  },
  "Security & audit":{
    "/v1/security/scan":"Scan text",
    "/v1/security/injection/eval":"Evaluate injection detection",
    "/v1/security/audit":"View audit log",
    "/v1/security/audit/verify":"Verify audit chain",
    "/v1/security/fairness/churn":"Review churn fairness",
    "/v1/security/robustness/vision":"Test vision robustness"
  },
  "System status":{
    "/health":"Check API health",
    "/ready":"Check database readiness",
    "/metrics":"View system metrics"
  }
};

export const tasks = Object.entries(sections).flatMap(([group,entries])=>
  Object.entries(entries).map(([path,title])=>{
    const operation = operations.find(o=>o.path===path);
    if(!operation) throw Error("Unknown task "+path);
    return {...operation,group,title};
  })
);
if(new Set(tasks.map(t=>t.path)).size!==operations.length) throw Error("Check API coverage");
export type Task = typeof tasks[number];
