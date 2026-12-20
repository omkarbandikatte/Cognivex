import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import ts from "typescript";

const source=ts.transpileModule(readFileSync("app/guidance.ts","utf8"),{
  compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}
}).outputText;
const {checkOrders,explain,template,importResult,ordersPath}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
const check=(text,name="orders.csv")=>checkOrders(new File([text],name));
const row="A1,Acme,BOX,2,5.50,2025-01-01";
const required="external_ref,customer_name,product_sku,quantity,unit_price,order_date";
assert.equal(template,required+",notes\r\n");
assert.equal(await check(required+"\n"+row),"");
assert.equal(await check(template+row+","),"");
assert.equal(await check("\uFEFF"+required.toUpperCase().split(",").map(n=>'"'+n+'"').join(",")+"\n"+row),"");
assert.match(await check("customer_name\nAcme"),/external_ref.*product_sku.*quantity.*unit_price.*order_date/);
assert.match(await check(required.replaceAll(",",";")) ,/commas/);
assert.match(await check(template),/at least one order/);
assert.match(await check(""),/empty/);
assert.match(await check("x","file.xlsx"),/Export/);
assert.match(await check(required+",quantity\n"+row+",2"),/only once/);
assert.match(await check("x".repeat(5242881)),/5 MB/);
const message=explain({path:ordersPath},422,"missing required columns: ['quantity']");
assert.match(message,/quantity/);
assert.doesNotMatch(message,/422|\[|missing required/);
const report=importResult({report:{rejections:[{line:4,reason:"quantity: Input should be greater than 0"}]}});
assert.match(report.report.rejections[0].reason,/Whole number/);
console.log("Order guidance tests passed.");
