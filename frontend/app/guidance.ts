import type {Field,Task} from "./catalog";

export const ordersPath="/v1/ingestion/orders";
export const columns=[
  ["external_ref","ORD-1042","Order ID, up to 200 characters. Repeat it for items in the same order."],
  ["customer_name","Acme Logistics","Use the exact name of an existing customer."],
  ["product_sku","BOX-100","Use an existing product code."],
  ["quantity","4","Whole number from 1 to 10,000."],
  ["unit_price","12.50","Price per item, above 0 and up to 1,000,000. Use up to two decimals and no currency symbol."],
  ["order_date","2025-03-12","Use YYYY-MM-DD or DD/MM/YYYY, from 2000 through today."],
  ["notes","Dock 4","Optional. Up to 2,000 characters."]
];
const required=columns.slice(0,6).map(c=>c[0]);
export const template=columns.map(c=>c[0]).join(",")+"\r\n";

export async function checkOrders(file:File):Promise<string>{
  if(file.size>5*1024*1024) return "Choose a CSV smaller than or equal to 5 MB.";
  if(!file.name.toLowerCase().endsWith(".csv")) return "Export your spreadsheet as a comma-separated CSV file.";
  let text:string;
  try{
    text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
  }catch{
    return "Save the file as a UTF-8 CSV and select it again.";
  }
  const [first,...rows]=text.trim().split(/\r\n?|\n/);
  if(!first) return "This file is empty. Start with the template and add at least one order.";
  if(!first.includes(",") && /[;\t]/.test(first)) return "Save your CSV with commas between columns instead of tabs or semicolons.";
  const names:string[]=[];
  let quoted=false,start=0;
  for(let i=0;i<=first.length;i++){
    if(first[i]==='"') quoted=!quoted;
    if(i===first.length || (first[i]==="," && !quoted)){
      names.push(first.slice(start,i).trim().replace(/^"|"$/g,"").trim().toLowerCase());
      start=i+1;
    }
  }
  if(quoted) return "Close the quotation marks around each column name.";
  const missing=required.filter(name=>!names.includes(name));
  if(missing.length) return "Add the following column names to the first row of your CSV — "+missing.join(", ")+".";
  if(new Set(names).size!==names.length) return "Use each column name only once in the first row.";
  if(!rows.some(row=>row.trim())) return "Add at least one order below the column names.";
  return "";
}

const examples:Record<string,string>={
  n_train:"Number of training images.",
  n_speakers:"Number of synthetic speakers to train on.",
  eval_reps:"Number of evaluation repetitions.",
  source_epochs:"Training passes on the source data.",
  steps:"Number of training steps.",
  runs:"Number of independent simulations.",
  q_episodes:"Number of training episodes for Q-learning.",
  dqn_steps:"Number of training steps for the deep Q-network.",
  ppo_iterations:"Number of policy updates for PPO.",
  stage:"Choose the next stage for this model version.",
  start:"First day to include in the report.",
  end:"Last day to include. Choose the start date or later.",
  mode:"Search by keyword (BM25), meaning (dense), or both (hybrid).",
  min_role:"Lowest access level allowed to read this document.",
  title:"Enter a descriptive document title.",
  question:"Ask a specific question in plain language.",
  text:"Paste or type the text you want to process.",
  run_id:"Use the ID returned when you started the run.",
  customer_id:"Use the customer ID from Explore customer features.",
  version:"Copy the version from training results or the model registry.",
  as_of:"Use data available on this date. Leave blank for the default date.",
  arm:"Enter the arm name returned by Assign an arm.",
  arms:"Enter 2–10 names separated by commas, such as control, variant.",
  probs:"Enter 2–10 probabilities from 0 to 1, such as 0.3, 0.6.",
  reward:"Choose 1 for success or 0 for no reward.",
  threshold:"Enter a probability greater than 0 and less than 1, such as 0.5.",
  seed:"Reuse a seed to repeat a random sequence.",
  stock:"Enter how many units are currently in stock.",
  top:"Number of customers to return.",top_k:"Number of likely tokens to sample from.",
  temperature:"Lower values make generated text more predictable.",
  max_new_tokens:"Maximum number of tokens to generate.",
  markdown:"Paste the document content, including any Markdown headings.",
  goal:"Describe the task you want the agent to complete.",
  epochs:"Number of passes through the training data.",
  limit:"Maximum number of audit events to show.",
  subject:"Enter a short summary of the issue.",body:"Describe what happened and what help is needed.",
  prompt:"Enter the opening text for the model to continue."
};

export function guidance(task:Task,f:Field){
  let meaning=examples[f.name] || f.description || "";
  if(f.name==="k") meaning=task.path.endsWith("segments")?"Number of customer groups.":task.path.endsWith("topics")?"Number of topics.":"Number of results to return.";
  if(f.name==="horizon") meaning=task.path.endsWith("forecast")?"Months to forecast.":"Decisions per simulation.";
  if(f.name==="name") meaning=task.path.includes("/rl/")?"Experiment name, such as checkout_v1.":"Model name from training or the registry.";
  if(f.format==="date") meaning+=" Use YYYY-MM-DD.";
  if(["integer","number"].includes(f.type) && !f.enum && f.name!=="threshold"){
    const range=f.minimum!=null && f.maximum!=null?" from "+f.minimum+" to "+f.maximum:f.minimum!=null?" of at least "+f.minimum:f.maximum!=null?" up to "+f.maximum:"";
    meaning+=" "+(f.type==="integer"?"Whole number":"Number")+range+".";
  }
  if(f.maxLength) meaning+=" "+(f.minLength?f.minLength+"–":"Up to ")+f.maxLength+" characters.";
  return meaning.trim();
}

export function explain(task:Task,status:number,detail:unknown){
  if(status===403) return "Your role cannot perform this task. Ask an administrator for access.";
  if(status===413) return task.path===ordersPath?"Choose a CSV up to 5 MB.":"Reduce the size of the input and try again.";
  if(status>=500) return "The service could not finish this task. Check the result before trying again.";
  if(status===409) return "This record already exists or has changed. Check its current status before continuing.";
  if(task.path===ordersPath){
    const missing=required.filter(c=>typeof detail==="string" && detail.includes("'"+c+"'"));
    return missing.length?"Add these columns to the first row — "+missing.join(", ")+".":"Check that the file is a UTF-8 CSV with commas between values and matching columns on each row.";
  }
  if(status===404) return typeof detail==="string" && /model/i.test(detail)?"Train or register the required model before running this task.":"No matching record was found. Check the name or ID and your organization.";
  if(typeof detail==="string"){
    if(/months of history/i.test(detail)) return "Import at least six months of completed orders to forecast revenue.";
    if(/customers have orders/i.test(detail)) return "Choose fewer groups or a later date with more customers who placed orders.";
    if(/start must/i.test(detail)) return "Choose an end date on or after the start date.";
  }
  if(Array.isArray(detail)){
    const field=task.fields.find(f=>detail.some(d=>Array.isArray(d?.loc)&&d.loc.at(-1)===f.name));
    if(field) return "Check "+field.name.replaceAll("_"," ")+". "+(guidance(task,field)||"Enter a valid value.");
  }
  if(task.fields.some(f=>f.location==="file")) return "Check the file type and contents against the upload instructions.";
  return "Check the input values and make sure the required data is available in your organization.";
}

export function importResult(value:unknown){
  const report=(value as {report?:{rejections?:{line:number;reason:string}[]}})?.report;
  if(!Array.isArray(report?.rejections)) return value;
  report.rejections=report.rejections.map(({line,reason})=>{
    const column=columns.find(([name])=>reason.startsWith(name+":"));
    const fix=column?column[0]+" — "+column[2]:
      reason.startsWith("unknown customer")?"Use a customer name already listed in your organization.":
      reason.startsWith("unknown product")?"Use a product SKU already listed in your organization.":"Check this row against the CSV template.";
    return {line,reason:fix};
  });
  return value;
}
