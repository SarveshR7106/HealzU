/**
 * Centralized frontend configuration pointing to the Flask + Flask-SocketIO backend.
 * Override via VITE_FLASK_SERVER_URL in frontend/.env if running on another LAN IP.
 */
export const FLASK_SERVER_URL =
  import.meta.env.VITE_FLASK_SERVER_URL || "http://localhost:5000";

export const DEFAULT_PATIENT_ID =
  import.meta.env.VITE_DEFAULT_PATIENT_ID || "patient_001";
