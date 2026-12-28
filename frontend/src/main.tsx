import "@fontsource/anton/400.css";
import { StrictMode, type ComponentType } from "react";
import { createRoot } from "react-dom/client";
import "./styles/app.css";

/** A phone is a camera for the bridge, everything else is the app. `?camera` makes any device a camera. */
const isPhone = () =>
  new URLSearchParams(location.search).has("camera") || (window.matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) <= 600);

const page: Promise<ComponentType> = isPhone() ? import("./phone/PhoneCamera").then((m) => m.PhoneCamera) : import("./App").then((m) => m.App);

void page.then((Page) =>
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <Page />
    </StrictMode>,
  ),
);
