"""HTTP REST and Flask-SocketIO route registration for HealzU."""

from routes.api_routes import create_api_blueprint
from routes.socket_events import SocketGateway

__all__ = [
    "SocketGateway",
    "create_api_blueprint",
]
