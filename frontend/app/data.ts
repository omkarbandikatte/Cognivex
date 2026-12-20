export type Month = {month: string; revenue: number; orders: number};
export type Dashboard = {
  months: Month[];
  counts?: Record<string,number>;
  segments: {segment: string; customers: number}[];
};

export const labels = ["Total revenue", "Total orders", "Avg. order value"];
export function metrics(rows: Month[]) {
  const revenue = rows.reduce((a,b)=>a+b.revenue,0);
  const orders = rows.reduce((a,b)=>a+b.orders,0);
  return [revenue, orders, orders ? revenue/orders : 0];
}

export function format(value: number, metric: number) {
  return (metric === 1 ? "" : "$") + value.toLocaleString("en-US", {
    minimumFractionDigits: metric === 1 ? 0 : 2, maximumFractionDigits: metric === 1 ? 0 : 2
  });
}

export function date(month: string) {
  return new Date(month+"-01T00:00Z").toLocaleDateString("en-US", {month:"short", year:"numeric", timeZone:"UTC"});
}
