import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import ts from "typescript";

async function load(name){
  const source=ts.transpileModule(readFileSync("app/"+name+".ts","utf8"),{
    compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}
  }).outputText;
  return import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
}
const {calendar,daily,csv}=await load("report-data");
const {format,metrics}=await load("data");
const rows=calendar([{month:"2023-12",revenue:50,orders:1},{month:"2024-02",revenue:70,orders:3}]);
assert.deepEqual(rows[1],{month:"2024-01",revenue:0,orders:0});
assert.deepEqual(metrics(rows),[120,4,30]);
assert.equal(format(1.23,0),"$1.23");
assert.deepEqual(calendar([]),[]);
const days=daily("2024-02",[{day:"2024-02-29",units:5,revenue:70,orders:3}]);
assert.equal(days.length,29);
assert.equal(days[0].orders,0);
assert.match(csv(days,true),/2024-02-29,70.00,3,23.33,5/);
assert.match(csv(rows,false),/2024-01,0.00,0,/);
console.log("Report calculations passed.");
