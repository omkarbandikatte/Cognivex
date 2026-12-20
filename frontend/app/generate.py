import inspect
import json
from pathlib import Path

from cognivex_api import main

spec = main.app.openapi()
schemas = spec["components"]["schemas"]
roles = {}
for router_name, router in vars(main).items():
    if not router_name.endswith("_router"):
        continue
    for route in router.routes:
        for dep in route.dependant.dependencies:
            if getattr(dep.call, "__name__", "") == "checker":
                roles[route.path] = inspect.getclosurevars(dep.call).nonlocals["minimum"].value


def resolve(schema):
    if "$ref" in schema:
        return schemas[schema["$ref"].split("/")[-1]]
    return schema


def field(name, location, schema, required):
    data = resolve(schema)
    if "anyOf" in data:
        data = {**data, **resolve(data["anyOf"][0])}
    return dict(
        name=name,
        location=location,
        required=required,
        **{k: v for k, v in data.items() if k not in ("title", "anyOf", "$ref")},
    )


operations = []
for path, methods in spec["paths"].items():
    if path.startswith(("/v1/auth/", "/v1/reporting/")):
        continue  # Dedicated account and reporting screens
    for method, operation in methods.items():
        fields = [
            field(p["name"], p["in"], p["schema"], p["required"])
            for p in operation.get("parameters", [])
        ]
        for mime, body in operation.get("requestBody", {}).get("content", {}).items():
            schema = resolve(body["schema"])
            for name, prop in schema["properties"].items():
                fields.append(
                    field(
                        name,
                        "file" if mime.startswith("multipart") else "body",
                        prop,
                        name in schema.get("required", []),
                    )
                )
        if path == "/mcp":
            fields.append(field("request", "rpc", {"type": "object"}, True))
        print(len(operations), path, roles.get(path), ",".join(f["name"] for f in fields))
        operations.append(
            dict(path=path, method=method.upper(), role=roles.get(path, "public"), fields=fields)
        )

Path(__file__).with_name("operations.json").write_text(
    json.dumps(operations, indent=2) + "\n", encoding="utf8"
)
