document.documentElement.classList.add("js");

// Highlight the current section in the top bar.
const links = [...document.querySelectorAll(".top nav a")];
const targets = links.map((a) => document.querySelector(a.getAttribute("href")));
if ("IntersectionObserver" in window) {
  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) links.forEach((a, i) => a.classList.toggle("is-on", targets[i] === e.target));
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  targets.forEach((t) => t && seen.observe(t));

  // Videos play only while they are on screen.
  const play = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) e.target.play().catch(() => {});
      else e.target.pause();
    }
  }, { threshold: 0.25 });
  document.querySelectorAll("video").forEach((v) => play.observe(v));
}

// Examples: one strip at a time, grouped by task.
const gallery = document.querySelector("[data-gallery]");
if (gallery) {
  const tabs = [...gallery.querySelectorAll("[role=tab]")];
  const figures = [...gallery.querySelectorAll(".viewer figure")];
  const count = gallery.querySelector("[data-count]");
  let task = "detection";
  let index = 0;
  const show = () => {
    const group = figures.filter((f) => f.dataset.task === task);
    index = (index + group.length) % group.length;
    figures.forEach((f) => f.classList.toggle("is-on", f === group[index]));
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.task === task)));
    count.textContent = `${index + 1} / ${group.length}`;
  };
  tabs.forEach((t) => t.addEventListener("click", () => { task = t.dataset.task; index = 0; show(); }));
  gallery.querySelector("[data-prev]").addEventListener("click", () => { index -= 1; show(); });
  gallery.querySelector("[data-next]").addEventListener("click", () => { index += 1; show(); });
  gallery.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { index -= 1; show(); }
    if (e.key === "ArrowRight") { index += 1; show(); }
  });
  show();
}

// Copy BibTeX.
const copy = document.querySelector("[data-copy]");
if (copy) {
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.querySelector("[data-bib]").textContent);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select and copy";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1600);
  });
}
