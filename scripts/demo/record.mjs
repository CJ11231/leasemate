// Records the README demo against the live site: a video (-> GIF via make-gif.sh) and three
// screenshots. Asks two real questions, so it costs about USD 0.002 and counts against the
// daily demo budget. Usage: SITE=https://… API=https://… npm run record
// `npm run chat-shot` retakes only docs/img/chat.png (one question, no video).
import { mkdirSync, readdirSync, renameSync, rmSync } from "node:fs";
import { chromium } from "playwright";

const SITE = process.env.SITE ?? "https://leasemate-cp9m.onrender.com";
const API = process.env.API ?? "https://leasemate-api-y6k5.onrender.com";
const OUT = new URL("../../docs/img/", import.meta.url).pathname;
const VIDEO_DIR = new URL("./video/", import.meta.url).pathname;
const SIZE = { width: 1280, height: 720 };

const RATE_QUESTION =
  "Please calculate the monthly rate: car price CHF 60,000, down payment CHF 12,000, residual value CHF 24,000, 60 months, 2.9 % interest.";
const FACT_QUESTION = "What do I pay for each extra kilometre?";
const SHOT_QUESTION =
  "Please calculate the monthly rate: car price CHF 55,000, down payment CHF 10,000, residual value CHF 22,000, 48 months, 3.5 % interest.";

const pause = (ms) => new Promise((r) => setTimeout(r, ms));

// The free API sleeps after 15 idle minutes: wake it before recording, so the video shows answers,
// not the wake-up notice. /health does not touch the LLM or the budget.
async function wakeApi() {
  for (let i = 0; i < 60; i++) {
    try {
      if ((await fetch(`${API}/health`)).ok) return;
    } catch {}
    await pause(3000);
  }
  throw new Error("API did not wake up");
}

// The README's chat screenshot: the question at the top, then the answer with "How I got this"
// opened. Taller than the video so the tool call fits. Different numbers from the video's
// question, so the answer is not served from the answer cache (which would show cost 0).
async function chatShot() {
  await wakeApi();
  const browser = await chromium.launch();
  const context = await browser.newContext({
    viewport: { width: 1280, height: 1000 },
    deviceScaleFactor: 2,
    locale: "en-GB",
  });
  await context.addInitScript(() => localStorage.setItem("leasemate.lang", "en"));
  const page = await context.newPage();
  await page.goto(`${SITE}/#/`);
  const box = page.getByRole("textbox");
  await box.fill(SHOT_QUESTION);
  await box.press("Enter");
  const card = page.locator(".answer-card").first();
  await card.waitFor({ timeout: 60_000 });
  await card.locator("details.how > summary").click();
  // Scroll so the question sits right below the sticky header.
  await page.evaluate(() => {
    const header = document.querySelector("header")?.getBoundingClientRect().height ?? 0;
    const question = document.querySelector(".msg-user");
    if (question) window.scrollTo(0, question.getBoundingClientRect().top + window.scrollY - header - 16);
  });
  await pause(800);
  await page.screenshot({ path: `${OUT}chat.png` });
  await browser.close();
  console.log(`screenshot: ${OUT}chat.png`);
}

async function main() {
  await wakeApi();
  await pause(30_000); // the embedding model preloads in the background after a wake (~20 s)

  rmSync(VIDEO_DIR, { recursive: true, force: true });
  mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();
  const context = await browser.newContext({
    viewport: SIZE,
    deviceScaleFactor: 2, // crisp screenshots; the video is recorded at SIZE
    recordVideo: { dir: VIDEO_DIR, size: SIZE },
    locale: "en-GB",
  });
  await context.addInitScript(() => localStorage.setItem("leasemate.lang", "en"));
  const page = await context.newPage();

  // 1. Chat: a rate calculation, then "How I got this" (tool call with its arguments).
  await page.goto(`${SITE}/#/`);
  await page.getByRole("button", { name: "EN", exact: true }).click();
  await pause(1500);
  await page.getByRole("button", { name: RATE_QUESTION }).click();
  const first = page.locator(".answer-card").first();
  await first.waitFor({ timeout: 60_000 });
  await pause(2500);
  await first.locator("details.how > summary").click();
  await first.locator("details.how").scrollIntoViewIfNeeded();
  await pause(3500);
  await page.screenshot({ path: `${OUT}chat.png` });

  // 2. A fact question, typed, with its source opened.
  const box = page.getByRole("textbox");
  await box.click();
  await box.pressSequentially(FACT_QUESTION, { delay: 35 });
  await pause(400);
  await box.press("Enter");
  const second = page.locator(".answer-card").nth(1);
  await second.waitFor({ timeout: 60_000 });
  await second.scrollIntoViewIfNeeded();
  await pause(2000);
  await second.locator("details.citation > summary").first().click();
  await pause(3500);

  // 3. Evaluation page.
  await page.getByRole("link", { name: "Evaluation" }).click();
  await pause(2500);
  await page.screenshot({ path: `${OUT}evals.png` });
  await page.mouse.wheel(0, 600);
  await pause(2500);

  // 4. Ops page (the public preview; the live numbers need the token).
  await page.getByRole("link", { name: "Ops" }).click();
  await page.locator(".preview img").waitFor();
  await pause(1000);
  await page.screenshot({ path: `${OUT}ops.png` });
  await pause(1500);

  await context.close(); // writes the video
  await browser.close();
  const [video] = readdirSync(VIDEO_DIR).filter((f) => f.endsWith(".webm"));
  renameSync(`${VIDEO_DIR}${video}`, `${VIDEO_DIR}demo.webm`);
  console.log(`video: ${VIDEO_DIR}demo.webm, screenshots: ${OUT}{chat,evals,ops}.png`);
}

(process.argv.includes("--chat-shot") ? chatShot() : main()).catch((err) => {
  console.error(err);
  process.exit(1);
});
