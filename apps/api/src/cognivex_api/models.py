"""Import every module's models so `Base.metadata` is complete (used by Alembic and tests)."""

from cognivex_api.modules.agents.models import AgentMemory, AgentRun, AgentStep, ToolExecution
from cognivex_api.modules.audit.models import AuditEvent
from cognivex_api.modules.genai.models import LLMCall
from cognivex_api.modules.identity.models import ApiKey, Tenant
from cognivex_api.modules.ingestion.models import IngestionRun
from cognivex_api.modules.mlops.models import ModelVersion
from cognivex_api.modules.rag.models import KBChunk, KBDocument
from cognivex_api.modules.rl.models import BanditArm, BanditExperiment
from cognivex_api.modules.text.models import SupportTicket
from cognivex_api.modules.warehouse.models import Customer, Order, OrderLine, Product

__all__ = [
    "AgentMemory",
    "AgentRun",
    "AgentStep",
    "ApiKey",
    "AuditEvent",
    "BanditArm",
    "BanditExperiment",
    "Customer",
    "IngestionRun",
    "KBChunk",
    "KBDocument",
    "LLMCall",
    "ModelVersion",
    "Order",
    "OrderLine",
    "Product",
    "SupportTicket",
    "Tenant",
    "ToolExecution",
]
