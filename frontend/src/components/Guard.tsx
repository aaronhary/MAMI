import { Component, type ErrorInfo, type ReactNode } from "react";
import { bridge } from "../lib/bridge";

/** An error in one part of the page keeps the rest running: the part shows what went wrong, the bridge logs it. */
export class Guard extends Component<{ name: string; children: ReactNode; quiet?: boolean }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    bridge.reportError(`${this.props.name}: ${error.message}\n${error.stack ?? ""}\n${info.componentStack ?? ""}`);
  }

  render() {
    const e = this.state.error;
    if (!e) return this.props.children;
    if (this.props.quiet) return null;
    return (
      <div className="guard" role="alert">
        <b>Something went wrong here ({this.props.name})</b>
        <code>{e.message}</code>
        <button className="comic small outline" onClick={() => this.setState({ error: null })}>
          Try again
        </button>
      </div>
    );
  }
}
