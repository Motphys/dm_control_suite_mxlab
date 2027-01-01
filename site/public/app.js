import { translate } from "./en.mjs";

function preferredLanguage() {
  const requested = new URLSearchParams(location.search).get("lang");
  if (requested === "zh" || requested === "en") return requested;
  try {
    const saved = localStorage.getItem("dmcontrol.lang");
    if (saved === "zh" || saved === "en") return saved;
  } catch {
    // Storage may be blocked. URL links and in-page switching still work.
  }
  return navigator.language.startsWith("zh") ? "zh" : "en";
}
let language = preferredLanguage();

const t = (source) => (language === "en" ? translate(source) : source);

// Bind the initial HTML once, before any task-specific content is rendered.
function staticCopy() {
  const bindings = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const source = node.data.trim();
    if (translate(source) !== source) {
      const original = node.data;
      bindings.push(() => (node.data = original.replace(source, t(source))));
    }
  }
  for (const attr of ["aria-label", "placeholder", "title"]) {
    for (const node of document.querySelectorAll(`[${attr}]`)) {
      const source = node.getAttribute(attr);
      bindings.push(() => node.setAttribute(attr, t(source)));
    }
  }
  return bindings;
}
const bindings = staticCopy();
function localizePage() {
  document.documentElement.lang = language === "en" ? "en" : "zh-CN";
  document.title = t("训练看板 · MotrixLab");
  for (const update of bindings) update();
  const button = document.getElementById("language");
  button.textContent = language === "en" ? "中文" : "EN";
  button.lang = language === "en" ? "zh-CN" : "en";
  button.title = language === "en" ? "切换到中文" : "Switch to English";
  button.setAttribute("aria-label", button.title);
}
localizePage();

function matchesTask(item, category, query) {
  return [item.id, item.name, translate(item.name), category, translate(category)]
    .join(" ")
    .toLowerCase()
    .includes(query);
}

const el = (id) => document.getElementById(id);
const labels = {
  return: "平均回报",
  speed: "前进速度",
  radius: "回合末水平半径",
  remaining: "回合末球到目标距离",
  horizontal_speed: "质心水平速率",
  head_height: "头部高度",
  height: "躯干高度",
  spin: "有向角速度",
  lifted: "接触抬起时间占比",
  score: "达标占比",
  position_norm: "平均位置范数",
  velocity_norm: "平均速度范数",
  distance_cm: "回合平均距离",
  occupancy: "训练命中占比",
  success: "训练成功率",
};

const text = (id, value) => {
  el(id).textContent = value;
};
function make(tag, value, cls) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
const number = (n) => n.toLocaleString(document.documentElement.lang);
const decimal = (n) => n.toFixed(n !== 0 && Math.abs(n) < 0.005 ? 4 : 2);
const measure = (n, u) => decimal(u === "%" ? n * 100 : n);
function valueWithUnit(node, value, unit) {
  node.replaceChildren(String(value) + " ", make("small", unit));
}
function svgNode(name, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, v] of Object.entries(attrs)) node.setAttribute(key, v);
  return node;
}
function icon(name) {
  const svg = svgNode("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
  svg.append(svgNode("use", { href: "#i-" + name }));
  return svg;
}
const groups = [
  [
    "walking",
    "运动控制",
    [
      "walker",
      "runner",
      "stander",
      "hopper-hop",
      "hopper-stand",
      "cheetah",
      "humanoid-walk",
      "humanoid-run",
      "humanoid-stand",
    ],
  ],
  ["quad", "四足运动", ["quadruped-walk", "quadruped-run", "quadruped-escape", "quadruped-fetch"]],
  [
    "arm",
    "操纵与触达",
    ["reacher", "manipulator-bring-ball", "finger-spin", "finger-turn-easy", "finger-turn-hard"],
  ],
  ["control", "基础控制", ["lqr-2-1", "lqr-6-2", "point_mass"]],
];
let data, task, best;
const sidebar = el("sidebar"),
  drawer = el("drawer"),
  mobile = matchMedia("(max-width: 980px)");
function navMode() {
  if (drawer.open) drawer.close();
  if (mobile.matches) drawer.append(sidebar);
  else document.body.insertBefore(sidebar, el("drawer"));
}
mobile.addEventListener("change", navMode);
navMode();
function openNav() {
  if (mobile.matches && !drawer.open) drawer.showModal();
  document.body.classList.remove("collapsed");
  el("filter").focus();
  revealTask();
}
function closeNav() {
  if (drawer.open) drawer.close();
  else {
    document.body.classList.add("collapsed");
    el("browse").focus();
  }
}
el("browse").onclick = openNav;
el("collapse").onclick = closeNav;
drawer.onclick = (e) => {
  if (e.target === drawer) drawer.close();
};
document.addEventListener("keydown", (e) => {
  if (!preview.open && e.key === "/" && !e.ctrlKey && !e.metaKey && e.target !== el("filter")) {
    e.preventDefault();
    openNav();
    el("filter").select();
  }
});
function revealTask() {
  const active = el("tasks").querySelector("[aria-current]");
  if (!active) return;
  const area = el("tasks").getBoundingClientRect(),
    box = active.getBoundingClientRect();
  if (box.top < area.top) el("tasks").scrollTop += box.top - area.top;
  if (box.bottom > area.bottom) el("tasks").scrollTop += box.bottom - area.bottom;
}
const folded = new Set();
function browse() {
  if (!data) return;
  const filter = el("filter").value.toLowerCase().trim();
  const entries = new Map(data.catalog.map((item) => [item.id.replace(/^dm-/, ""), item]));
  const published = new Map(data.results.map((r) => [r.id, r]));
  const nav = el("tasks"),
    scroll = nav.scrollTop;
  nav.replaceChildren();
  for (const [symbol, title, keys] of [...groups, ["control", "其他"]]) {
    const section = make("details"),
      head = make("summary");
    head.append(icon(symbol), t(title), icon("down"));
    section.append(head);
    for (const key of keys || entries.keys()) {
      const item = entries.get(key);
      entries.delete(key);
      if (!item || !matchesTask(item, title, filter)) continue;
      const run = published.get(item.id);
      const row = make(run ? "a" : "span", t(item.name), run?.passed ? "passed" : "pending");
      row.title = item.id + " · " + t(run?.status || "待发布");
      if (run) {
        row.href = "#" + item.id;
        if (task?.id === item.id) {
          row.setAttribute("aria-current", "page");
          row.append(icon("right"));
        }
        row.onclick = () => {
          if (drawer.open) drawer.close();
          if (row.hash === location.hash) window.scrollTo(0, 0);
        };
      }
      section.append(row);
    }
    if (section.children.length === 1) continue;
    section.open = !!filter || !folded.has(title) || !!section.querySelector("[aria-current]");
    section.ontoggle = () => {
      if (!filter) section.open ? folded.delete(title) : folded.add(title);
    };
    nav.append(section);
  }
  if (!nav.children.length) nav.append(make("p", t("没有匹配的任务")));
  nav.scrollTop = filter ? 0 : scroll;
  if (!filter) revealTask();
}
el("filter").oninput = () => {
  browse();
  if (data && !catalog.hidden) {
    listRuns();
    window.scrollTo(0, 0);
  }
};
let noticeTimer;
function notify(msg) {
  text("notice", msg);
  el("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (el("notice").hidden = true), 2000);
}
el("share").onclick = async () => {
  const url = new URL(location.href);
  url.searchParams.set("lang", language);
  url.hash = task ? sectionHash(activeSection?.key || "overview") : "overview";
  try {
    // Plain HTTP on the LAN may lack the secure Clipboard API.
    if (navigator.clipboard) await navigator.clipboard.writeText(url.href);
    else {
      const input = make("textarea");
      input.value = url.href;
      input.style.position = "fixed";
      document.body.append(input);
      input.select();
      let ok;
      try {
        ok = document.execCommand("copy");
      } finally {
        input.remove();
        el("share").focus();
      }
      if (!ok) throw new Error("copy");
    }
    notify(task ? t("已复制当前任务链接") : t("已复制总览链接"));
  } catch {
    window.prompt(task ? t("复制当前任务链接") : t("复制总览链接"), url.href);
  }
};
const video = el("video"),
  seek = el("seek");
function clock(t) {
  return [Math.floor(t / 60), Math.floor(t % 60)].map((v) => String(v).padStart(2, "0")).join(":");
}
function progress() {
  if (!task) return;
  const total = video.duration || task.seconds;
  seek.max = total;
  seek.value = video.currentTime;
  seek.style.setProperty("--played", (100 * video.currentTime) / total + "%");
  const duration = clock(video.currentTime) + " / " + clock(total);
  text("playTime", duration);
  seek.setAttribute("aria-valuetext", duration);
}
function playing() {
  el("play").replaceChildren(icon(video.paused ? "play" : "pause"));
  el("play").setAttribute("aria-label", video.paused ? t("播放") : t("暂停"));
}
function togglePlay() {
  if (video.paused)
    video.play().catch((e) => {
      if (e.name !== "AbortError") notify(t("视频暂时无法播放"));
    });
  else video.pause();
}
video.onloadedmetadata = () => {
  video.playbackRate = +el("rate").value;
  progress();
};
video.ontimeupdate = progress;
video.onplay = video.onpause = playing;
video.onclick = el("play").onclick = togglePlay;
seek.oninput = () => {
  video.currentTime = +seek.value;
  progress();
};
el("rate").onchange = () => (video.playbackRate = +el("rate").value);
el("full").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (el("replay").requestFullscreen) await el("replay").requestFullscreen();
    else video.webkitEnterFullscreen();
  } catch {
    notify(t("当前浏览器不支持全屏播放"));
  }
};
function spark(field) {
  const svg = svgNode("svg", { viewBox: "0 0 110 48", "aria-hidden": "true", class: "spark" });
  const values = task.evaluations.map((e) => e[field]);
  const measured = values.filter(Number.isFinite);
  const high = Math.max(0, ...measured),
    low = Math.min(0, ...measured);
  const pts = values.map((v, i) => [
    6 + (98 * i) / Math.max(1, values.length - 1),
    high === low ? 24 : 42 - (36 * (v - low)) / (high - low),
  ]);
  svg.append(
    svgNode("polyline", {
      points: pts.filter((_, i) => values[i] != null).join(" "),
      fill: "none",
      stroke: "#82a6e4",
      "stroke-width": 1.7,
    }),
  );
  const point = (i, active) =>
    svgNode("circle", {
      cx: pts[i][0],
      cy: pts[i][1],
      r: active ? 4.6 : 2.6,
      fill: active ? "#185bd9" : "white",
      stroke: active ? "white" : "#82a6e4",
      "stroke-width": 1.4,
    });
  if (values.length <= 12) pts.forEach((p, i) => values[i] != null && svg.append(point(i, false)));
  if (best[field] != null) svg.append(point(task.evaluations.indexOf(best), true));
  return svg;
}
function records(open) {
  el("history-panel").hidden = !open;
  el("records").setAttribute("aria-expanded", open);
  el("records").firstElementChild.textContent = open
    ? t("收起评估记录")
    : t(`查看全部 ${task.evaluations.length} 次评估`);
}
el("records").onclick = () => records(el("history-panel").hidden);
function evaluation() {
  records(false);
  text("conditions", t(`${best.num_envs} 个初态，每回合最多 ${task.seconds} 秒`));
  const fields = task.fields.map(([key, label, unit]) => [key, t(label), t(unit)]);
  const summary = [...fields];
  if (task.id === "dm-walker" && best.longest_seconds != null) {
    const longest = ["longest_seconds", t("最长连续达标均值"), t("秒")];
    fields.push(longest);
    summary.splice(
      0,
      4,
      ["walking", t("步态合格片段占比"), "%"],
      ["at_goal", t("高度与速度同时达标"), "%"],
      fields[3],
      longest,
    );
  }
  el("metrics").replaceChildren(
    ...summary.map(([key, label, unit]) => {
      const box = make("div"),
        dd = make("dd");
      if (best[key] == null) dd.textContent = "—";
      else valueWithUnit(dd, measure(best[key], unit), unit);
      box.append(make("dt", label), dd, spark(key));
      return box;
    }),
  );
  const join = language === "en" ? " " : "";
  text("definition", t(task.definition) + join + t("评估结果覆盖全部初态。"));
  const note =
    language === "en" ? task.note.split("。").filter(Boolean).map(translate).join(" ") : task.note;
  text(
    "method",
    [
      t(`评估种子 ${best.seed}。使用策略均值动作，每个初态只计首个回合。`),
      t(task.selection),
      note,
    ].join(join),
  );
  el("columns").replaceChildren(
    ...[t("更新轮次"), t("累计用时"), t("训练样本"), ...fields.map((f) => f[1])].map((x) =>
      make("th", x),
    ),
  );
  el("history").replaceChildren(
    ...task.evaluations.map((e) => {
      const row = make("tr");
      row.classList.toggle("selected", e === best);
      row.append(
        ...[
          number(e.iteration),
          e.wall_seconds.toFixed(2) + " " + t("秒"),
          number(e.iteration * task.batch),
          ...fields.map(([k, , u]) => (e[k] == null ? "—" : measure(e[k], u) + " " + u)),
        ].map((v) => make("td", v)),
      );
      return row;
    }),
  );
}

const managers = {
  metrics: "指标",
  observations: "观测",
  rewards: "奖励",
  actions: "动作",
  terminations: "终止",
  events: "事件",
};

// Keys are scoped to each Manager. For example, "success" may end an
// episode or only measure it.
const termNames = {
  actions: { motors: "电机控制" },
  terminations: {
    invalid: "状态异常",
    time_out: "回合超时",
    fallen: "跌倒",
    excessive_velocity: "角速度超限",
    invalid_touch: "触觉异常",
    low_body: "躯干过低",
    tilted: "倾斜过大",
    delivered: "送达目标",
    escaped: "成功逃离",
    low_head: "头部过低",
    excessive_speed: "速度超限",
    position_limit: "位移超限",
    speed_limit: "速度超限",
    success: "停留达标",
  },
  events: {
    pose: "初始姿态重置",
    clear: "计数清零",
    track: "连续停留计数",
    joints: "关节重置",
    heading_reset: "朝向扰动",
    base: "基座重置",
    velocity: "速度重置",
    target: "目标重置",
    ball: "球体重置",
    pitch: "俯仰角重置",
    legs: "腿部关节重置",
    point_pose: "质点位置重置",
    arm_pose: "机械臂重置",
  },
  metrics: {
    forward_speed: "前进速度",
    torso_height: "躯干高度",
    at_goal: "达标占比",
    relative_height: "相对高度",
    upright: "直立度",
    foot_contact: "足部接触",
    ball_goal_distance: "球到目标距离",
    touch: "触球",
    held_target: "停留达标",
    lateral_speed: "侧向速度",
    radial_distance: "径向距离",
    head_height: "头部高度",
    horizontal_speed: "水平速率",
    arm_speed_sq: "臂关节角速度均方值",
    grasp_distance: "抓取距离",
    distance: "目标距离",
    lifted: "抬起占比",
    on_target: "命中占比",
    spin_speed: "有向转速",
    position_norm: "位置范数",
    velocity_norm: "速度范数",
    success: "稳定达标",
    torso_upright: "躯干直立度",
  },
};

function table(id, fields, rows) {
  const headers = ["中文名称", "Term 名称", "实现函数 / 配置类", ...fields].map(t);
  const grid = make("table", null, "env-table " + id);
  const head = grid.createTHead().insertRow();
  for (const label of headers) {
    const th = make("th", label);
    th.scope = "col";
    head.append(th);
  }
  const body = grid.createTBody();
  body.id = id;
  for (const [label, name, fn, ...values] of rows) {
    // A registered observation can contribute several consecutive input slices.
    const lines = id === "obs-rows" ? values : [values];
    lines.forEach((line, index) => {
      const row = body.insertRow();
      if (index) row.className = "continuation";
      const cells = index ? line : [t(label), name, make("code", fn), ...line];
      cells.forEach((v, i) => {
        const column = index ? i + 3 : i;
        const cell = make(column ? "td" : "th");
        if (!column) cell.scope = "row";
        if (column < 3) cell.rowSpan = lines.length;
        cell.dataset.label = headers[column];
        cell.append(v);
        row.append(cell);
      });
    });
  }
  return grid;
}

function termTable(key, rows) {
  const field = {
    actions: "动作范围",
    terminations: "类型",
    events: "触发时机",
    metrics: "归约方式",
  };
  return table(
    key + "-terms",
    [field[key], "参数与行为"],
    rows.map(([, , name, detail, fn]) => {
      const label = termNames[key][name] || managers[key];
      if (key === "actions") {
        const range = detail.match(/\[[−\d.,\s-]+\]/)?.[0] ?? t("见说明");
        return [label, name, fn, range, t(detail)];
      }
      const [mode, ...description] = detail.split(" · ");
      return [label, name, fn, mode, t(description.join(" · "))];
    }),
  );
}

function observations(rows) {
  let offset = 0;
  const groups = new Map();
  for (const [label, name, size, description] of task.observations) {
    const slice = make("code", "policy[:, " + offset + ":" + (offset + size) + "]");
    offset += size;
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push({ label, size, slice, description });
  }
  const groupLabels = { leg_pitch: "双腿朝向", joint_velocity: "关节速度", state: "本体状态" };
  return table(
    "obs-rows",
    ["维度", "输入切片", "信号与顺序"],
    rows.map(([, , name, , fn]) => {
      const key = name.replace(/^policy\./, "");
      const items = groups.get(key);
      const grouped = items.length > 1;
      const label = grouped ? groupLabels[key] || "组合观测" : items[0].label;
      return [
        label,
        name,
        fn,
        ...items.map((item) => {
          const signal = make("div");
          if (key === "state") signal.append(make("b", t(item.label)), " ");
          signal.append(t(item.description));
          return [item.size, item.slice, signal];
        }),
      ];
    }),
  );
}

// The published snapshots distinguish Manager terms from factors inside a term.
function rewards(rows) {
  const components = task.reward.components.map(([title, scale, expression, meaning]) => [
    t(title),
    scale,
    t(expression),
    t(meaning),
  ]);
  const total = t(task.reward.total);
  const factors = components.filter((c) => c[1] === "乘数");
  const parts = components.filter((c) => c[1] !== "乘数");
  const shared = factors.length > 0 && rows.length === parts.length;
  const standalone = factors.length > 0 && parts.length === rows.length - 1;
  const combined = rows.length === 1 && parts.length > 1;
  // Each displayed term already includes any shared posture factor.
  const formula = shared ? parts.map(([label, scale]) => scale + " × " + label).join(" + ") : total;
  const sum = make("div", null, "sum");
  const result = make("span", formula);
  result.id = "reward-total";
  sum.append(
    make("strong", t("每步总奖励")),
    result,
    make("small", t("每步系数 = 权重 ×") + " " + 1 / task.fps + " s"),
  );
  const fallback = () => [
    table(
      "reward-terms",
      ["参数与行为"],
      rows.map(([, , name, detail, fn]) => ["奖励项", name, fn, detail]),
    ),
    sum,
  ];
  if (!combined && !standalone && parts.length !== rows.length) return fallback();

  const terms = rows.map(([, , name, detail, fn], i) => {
    const match = detail.match(/^权重\s*([-+\d.eE]+)\s*[·，]\s*/);
    if (!match) return null;
    const weight = Number(match[1]);
    const coefficient = Number((weight / task.fps).toPrecision(8));
    const behavior = t(detail.slice(match[0].length));
    let note = behavior;
    const calculation = make("div");
    let label;
    if (combined) {
      // Historical runs can register a single term for the entire reward.
      label = "组合奖励";
      for (const [title, , expression, meaning] of components) {
        calculation.append(make("div", title + " = " + expression), make("small", meaning));
      }
    } else if ((standalone || shared) && i === 0) {
      label = shared ? parts[0][0] : parts.length ? "平衡" : "站姿";
      calculation.append(factors.map((c) => c[2]).join(" × "));
      note = [...factors.map((c) => c[3]), behavior].join(language === "en" ? " " : "");
    } else {
      const part = parts[standalone ? i - 1 : i];
      label = part[0];
      calculation.append((shared ? parts[0][0] + " × " : "") + part[2]);
      if (part[3] !== behavior) note = [part[3], behavior].join(language === "en" ? " " : "");
    }
    calculation.append(make("small", note));
    return { name, fn, weight, coefficient, label, calculation };
  });
  if (terms.includes(null)) return fallback();
  const max = Math.max(1, ...terms.map((t) => Math.abs(t.coefficient)));
  const main = table(
    "reward-terms",
    ["权重", "每步系数", "计算方式"],
    terms.map((t) => {
      const bar = make("div", null, "coefficient"),
        track = make("span"),
        fill = make("i");
      fill.style.width = (Math.abs(t.coefficient) * 100) / max + "%";
      if (t.coefficient < 0) fill.className = "negative";
      track.append(fill);
      bar.append(
        track,
        String(t.coefficient).includes("e")
          ? String(t.coefficient)
          : t.coefficient.toLocaleString("en-US", {
              minimumFractionDigits: 2,
              maximumFractionDigits: 8,
            }),
      );
      return [t.label, t.name, t.fn, String(t.weight), bar, t.calculation];
    }),
  );
  return [main, sum];
}
const toc = el("toc"),
  tocButton = el("jump");
let sections = [],
  activeSection,
  chosenSection;

const catalog = el("catalog"),
  preview = el("preview"),
  clip = el("preview-video");
const categoryNames = new Map(groups.flatMap(([, title, keys]) => keys.map((key) => [key, title])));
const categoryFor = (r) => categoryNames.get(r.id.replace(/^dm-/, "")) || "其他";
const checkpoint = (r) => r.evaluations.find((e) => e.iteration === r.iteration);
let category = "",
  catalogScroll = 0;

function quickPlay(run) {
  text("preview-name", t(run.name));
  el("preview-link").href = "#" + run.id;
  clip.poster = run.poster;
  clip.src = run.video;
  preview.showModal();
  clip.play().catch(() => {}); // Native controls remain available if autoplay is blocked.
}
el("preview-close").onclick = () => preview.close();
preview.onclick = (e) => {
  if (e.target === preview) preview.close();
};
preview.onclose = () => {
  clip.pause();
  clip.removeAttribute("src");
  clip.load();
};

function median(values) {
  if (!values.length) return "—";
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return ((values[mid] + values[values.length - 1 - mid]) / 2).toFixed(2);
}

// Keep each reward trace in its own scale. X is wall time since launch.
function trace(run, best) {
  const points = run.curves.return;
  const values = points.map((p) => p[1]);
  const low = Math.min(...values),
    span = Math.max(...values) - low;
  const x = (t) => +(4 + (132 * t) / run.run_seconds).toFixed(2);
  const y = (v) => (span ? +(38 - (32 * (v - low)) / span).toFixed(2) : 22);
  const svg = svgNode("svg", {
    viewBox: "0 0 140 44",
    class: "trace",
    role: "img",
    "aria-label": t("训练回报，蓝点为最佳检查点"),
  });
  const d = points.map(([, v, t], i) => (i ? "L" : "M") + x(t) + " " + y(v)).join("");
  svg.append(
    svgNode("path", { d: d + "V42H" + x(points[0][2]) + "Z", fill: "#edf4ff" }),
    svgNode("path", {
      d,
      fill: "none",
      stroke: "#5087eb",
      "stroke-width": 1.7,
      "stroke-linejoin": "round",
    }),
  );
  const point = points.find((p) => p[0] === run.iteration);
  if (point)
    svg.append(
      svgNode("circle", {
        cx: x(best.wall_seconds),
        cy: y(point[1]),
        r: 4.3,
        fill: "#185bd9",
        stroke: "white",
        "stroke-width": 1.4,
      }),
    );
  return svg;
}

function runRow(run) {
  const row = make("li"),
    link = make("a", null, "run-link"),
    best = checkpoint(run);
  const play = make("button", null, "thumbnail");
  play.setAttribute("aria-label", t("回放") + t(run.name));
  const poster = make("img");
  poster.loading = "lazy";
  poster.alt = "";
  poster.src = run.poster;
  play.append(poster, icon("play"), make("span", clock(run.seconds)));
  play.onclick = () => quickPlay(run);
  link.href = "#" + run.id;
  const title = make("div", null, "run-name");
  title.append(make("h2", t(run.name)), make("small", run.id));
  const status = make("span", t(run.status), "status" + (run.passed ? " passed" : ""));
  if (run.passed) status.prepend(icon("check"));
  const [field, label, unit] = run.fields[0];
  const metric = make("div", null, "run-metric");
  metric.title = t(run.definition);
  metric.append(make("strong", measure(best[field], unit) + t(unit)), make("small", t(label)));
  const trend = make("div", null, "run-curve");
  trend.title = t("训练回报随实际用时变化，蓝点为最佳检查点");
  trend.append(trace(run, best));
  function figure(cls, label, value, unit) {
    const field = make("div", null, cls);
    field.append(make("small", label), make("strong", value), " " + unit);
    return field;
  }
  link.append(
    title,
    status,
    metric,
    trend,
    figure("run-step", t("最佳检查点"), number(run.iteration), t("轮")),
    figure("run-best", t("检查点用时"), best.wall_seconds.toFixed(2), t("秒")),
    figure("run-time", t("训练总用时"), run.run_seconds.toFixed(2), t("秒")),
    icon("right"),
  );
  row.append(play, link);
  return row;
}
function listRuns() {
  const query = el("filter").value.trim().toLowerCase();
  const runs = data.results.filter(
    (r) => (!category || category === categoryFor(r)) && matchesTask(r, categoryFor(r), query),
  );
  const order = el("ordering").value;
  if (order !== "latest") {
    const duration =
      order === "fastest" || order === "slowest"
        ? (r) => checkpoint(r).wall_seconds
        : (r) => r.run_seconds;
    const sign = order === "fastest" || order === "shortest" ? 1 : -1;
    runs.sort((a, b) => sign * (duration(a) - duration(b)));
  }
  el("runs").replaceChildren(...runs.map(runRow));
  el("no-runs").hidden = runs.length > 0;
  for (const button of el("categories").children)
    button.setAttribute("aria-pressed", button.value === category);
}

function showHardware(id, runs) {
  const row = el(id);
  row.replaceChildren();
  for (const key of ["cpu", "gpu"]) {
    const model = runs[0]?.hardware?.[key];
    const common = runs.every((run) => run.hardware?.[key] === model);
    const item = make("span");
    item.append(make("b", key.toUpperCase()), common ? model || t("未记录") : t("因任务而异"));
    row.append(item);
  }
}

function showCatalog(refreshing) {
  if (task) video.pause();
  task = best = null;
  sections = [];
  activeSection = chosenSection = null;
  document.title = t("任务总览 · MotrixLab");
  for (const node of [el("result"), el("message"), tocButton, el("crumb-name")]) {
    node.hidden = true;
  }
  catalog.hidden = false;
  el("home").setAttribute("aria-current", "page");
  const runs = data.results;
  showHardware("catalog-hardware", runs);
  const timing = runs.map((r) => t(r.simulation).split(" · ").slice(0, 2));
  const common = new Set(timing.map((pair) => pair.join(" · "))).size === 1 ? timing[0] : [];
  el("catalog-info").replaceChildren(...["APPO", ...common].map((s) => make("span", s)));
  valueWithUnit(
    el("catalog-count"),
    runs.filter((r) => r.passed).length,
    "/ " + data.catalog.length,
  );
  valueWithUnit(el("catalog-best"), median(runs.map((r) => checkpoint(r).wall_seconds)), t("秒"));
  valueWithUnit(el("catalog-time"), median(runs.map((r) => r.run_seconds)), t("秒"));
  const categories = ["", ...groups.map((g) => g[1]), "其他"];
  el("categories").replaceChildren();
  if (!runs.some((r) => categoryFor(r) === category)) category = "";
  for (const title of categories) {
    const count = title ? runs.filter((r) => categoryFor(r) === title).length : runs.length;
    if (!count && title) continue;
    const button = make("button", t(title || "全部"));
    button.value = title;
    button.append(make("span", count));
    button.onclick = () => {
      category = title;
      listRuns();
    };
    el("categories").append(button);
  }
  browse();
  listRuns();
  if (!refreshing) window.scrollTo(0, catalogScroll);
}
el("ordering").onchange = listRuns;
for (const button of el("views").children)
  button.onclick = () => {
    catalog.classList.toggle("gallery", button.dataset.view === "grid");
    for (const item of el("views").children) item.setAttribute("aria-pressed", button === item);
  };
for (const home of document.querySelectorAll('a[href="#overview"]'))
  home.onclick = () => {
    catalogScroll = 0;
    if (drawer.open) drawer.close();
    if (!catalog.hidden) window.scrollTo(0, 0);
  };

function sectionHash(key) {
  return "#" + task.id + (key === "overview" ? "" : "/" + key);
}
function showDesign() {
  text("simulation", t(task.simulation));
  text("term-count", t(`${task.environment.length} 个 Term`));
  text("crumb-name", t(task.name));
  el("terms").replaceChildren();
  el("toc-items").replaceChildren();
  sections = [];
  activeSection = chosenSection = null;
  function link(key, label, target, count) {
    const anchor = make("a", t(label));
    anchor.href = sectionHash(key);
    if (count) anchor.append(make("span", count));
    anchor.onclick = () => {
      toggleMenu(false);
      if (location.hash === anchor.hash) jumpTo(key);
    };
    el("toc-items").append(anchor);
    sections.push({ key, label: t(label), anchor, target });
  }
  link("overview", "训练概览", el("task-heading"));
  link("evaluation", "策略评估", el("evaluation"));
  link("design", "环境设计", el("design"));
  for (const [key, label] of Object.entries(managers)) {
    const rows = task.environment.filter((t) => t[1] === key);
    if (!rows.length) continue;
    const section = make("section");
    section.id = "group-" + key;
    const heading = make("h3", t(label));
    heading.id = "heading-" + key;
    heading.append(make("span", rows.length));
    section.setAttribute("aria-labelledby", heading.id);
    const title = make("div", null, "bar section-title");
    title.append(heading);
    if (key === "observations") {
      const size = task.observations.reduce((sum, row) => sum + row[2], 0);
      title.append(make("span", t(`策略输入 policy · ${size} 维`)));
    }
    section.append(title);
    if (key === "rewards") section.append(...rewards(rows));
    else if (key === "observations") section.append(observations(rows));
    else section.append(termTable(key, rows));
    section.querySelector("table").setAttribute("aria-labelledby", heading.id);
    el("terms").append(section);
    link(key, label, section, rows.length);
  }
  for (const { target } of sections) target.tabIndex = -1;
  tocButton.hidden = false;
}

function toggleMenu(open) {
  tocButton.setAttribute("aria-expanded", open);
  toc.classList.toggle("open", open);
}
tocButton.onclick = () => {
  const open = !toc.classList.contains("open");
  toggleMenu(open);
  if (open) activeSection.anchor.focus({ preventScroll: true });
};
document.addEventListener("click", (e) => {
  if (toc.classList.contains("open") && !toc.contains(e.target) && !tocButton.contains(e.target))
    toggleMenu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && toc.classList.contains("open")) {
    toggleMenu(false);
    tocButton.focus();
  }
});
el("to-top").onclick = () => {
  toggleMenu(false);
  if (location.hash === sectionHash("overview")) jumpTo("overview");
  else location.hash = sectionHash("overview");
};

function markSection() {
  if (!sections.length) return;
  const atEnd = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const threshold = el("header").offsetHeight + 36;
  let current = sections[0];
  for (const item of sections) {
    if (item.target.getBoundingClientRect().top > threshold) break;
    current = item;
  }
  // The last few sections may all fit on screen at the bottom.
  if (atEnd && scrollY > 0) current = chosenSection || sections.at(-1);
  else chosenSection = null;
  el("crumb-name").hidden = scrollY < 70;
  if (current === activeSection) return;
  activeSection?.anchor.removeAttribute("aria-current");
  current.anchor.setAttribute("aria-current", "location");
  activeSection = current;
  text("jump-label", current.label);
}
function jumpTo(key) {
  const item = sections.find((item) => item.key === key) || sections[0];
  if (!item) return;
  item.target.focus({ preventScroll: true });
  if (item === sections[0]) window.scrollTo(0, 0);
  else item.target.scrollIntoView({ block: "start" });
  chosenSection = item;
  markSection();
}
window.addEventListener("scroll", markSection, { passive: true });
new ResizeObserver(markSection).observe(el("content"));
function route(refreshing = false) {
  const [run, key] = location.hash.slice(1).split("/");
  if (preview.open) preview.close();
  if (drawer.open) drawer.close();
  if (!run || run === "overview") {
    showCatalog(refreshing);
    return;
  }
  if (!catalog.hidden) {
    catalogScroll = scrollY;
    catalog.hidden = true;
    el("home").removeAttribute("aria-current");
  }
  // Old bookmarks included a frequency suffix. Keep the task and section.
  const id = run.split("@")[0];
  if (run !== id) history.replaceState(null, "", location.hash.replace(run, id));
  if (refreshing || id !== task?.id) show(id);
  if (!refreshing && (key || scrollY || activeSection)) jumpTo(key);
  else markSection();
}

function show(id) {
  task = data.results.find((t) => t.id === id) || data.results[0];
  if (!task) {
    text("message", t("还没有发布的训练记录"));
    return;
  }
  el("message").hidden = true;
  el("result").hidden = false;
  document.title = t(task.name) + " · MotrixLab";
  browse();
  text("name", t(task.name));
  text("task", task.id);
  text("description", t(task.description));
  showHardware("task-hardware", [task]);
  const status = el("status");
  status.classList.toggle("passed", task.passed);
  status.textContent = t(task.status);
  if (task.passed) status.prepend(icon("check"));
  best = checkpoint(task);
  text("seed", best.train_seed);
  valueWithUnit(el("best"), number(task.iteration), t("轮"));
  valueWithUnit(el("bestTime"), best.wall_seconds.toFixed(2), t("秒"));
  valueWithUnit(el("wallTime"), task.run_seconds.toFixed(2), t("秒"));
  if (video.getAttribute("src") !== task.video) {
    video.pause();
    video.poster = task.poster;
    video.src = task.video;
    video.load();
    playing();
    progress();
  }
  text("videoInfo", task.fps + " fps");
  const selector = el("metric"),
    prev = selector.value;
  selector.replaceChildren(...Object.keys(task.curves).map((k) => new Option(t(labels[k]), k)));
  if (task.curves[prev]) selector.value = prev;
  evaluation();
  showDesign();
  draw();
}

let timed = true;
function draw() {
  if (!task) return;
  const key = el("metric").value,
    values = task.curves[key];
  const plot = el("plot"),
    svg = el("chart"),
    cursor = el("cursor"),
    tip = el("tip");
  const W = plot.clientWidth,
    H = plot.clientHeight;
  if (W < 100 || H < 80) return;
  const ratio = ["score", "occupancy", "success", "lifted"].includes(key);
  const unit = ratio
    ? "%"
    : {
        speed: "m/s",
        horizontal_speed: "m/s",
        velocity_norm: "m/s",
        height: "m",
        head_height: "m",
        position_norm: "m",
        radius: "m",
        remaining: "m",
        distance_cm: "cm",
        spin: "rad/s",
      }[key] || "";
  const raw = values.map((p) => p[1]),
    peak = Math.max(...raw);
  const end = timed ? task.run_seconds : task.evaluations.at(-1).iteration;
  const ticks = W < 390 ? 3 : 6;
  const quantum = Math.max(
    1,
    10 ** Math.floor(Math.log10(end / ticks)) / (end / ticks < 100 ? 2 : 10),
  );
  const maxX = Math.ceil(end / (ticks * quantum)) * ticks * quantum;
  const low = ratio ? 0 : Math.min(0, Math.floor(Math.min(...raw)));
  const span = Math.max(0, peak) - low || 1;
  const tick = 10 ** Math.floor(Math.log10(span / 4));
  const top = ratio
    ? peak > 0 && peak < 0.001
      ? 10 ** Math.ceil(Math.log10(peak))
      : 1
    : low + Math.ceil(span / (4 * tick)) * 4 * tick;
  const L = ratio && top < 1 ? 70 : 48,
    R = W - 23,
    T = 14,
    B = H - 29;
  const X = (n) => L + (n / maxX) * (R - L),
    Y = (v) => T + ((top - v) / (top - low)) * (B - T);
  const x = (p) => X(p[timed ? 2 : 0]);
  svg.replaceChildren();
  svg.setAttribute("aria-label", t(labels[key]) + ", " + t(`${values.length} 个数据点`));
  const add = (tag, attrs, label = "") => {
    const node = svgNode(tag, attrs);
    node.textContent = label;
    svg.append(node);
    return node;
  };
  const gradient = add("linearGradient", { id: "area", x2: 0, y2: 1 });
  for (const [offset, opacity] of [
    [0, 0.17],
    [1, 0.018],
  ])
    gradient.append(svgNode("stop", { offset, "stop-color": "#3476fb", "stop-opacity": opacity }));
  for (let i = 0; i <= 4; i++) {
    const v = low + ((top - low) * i) / 4;
    add("line", {
      x1: L,
      y1: Y(v),
      x2: R,
      y2: Y(v),
      stroke: "#dce3ed",
      "stroke-dasharray": i ? "3 4" : "none",
    });
    add(
      "text",
      { x: L - 9, y: Y(v) + 4, "text-anchor": "end" },
      ratio ? (v * 100).toFixed(top < 1 ? 4 : 0) + "%" : number(+v.toFixed(2)),
    );
  }
  for (let i = 0; i <= ticks; i++) {
    const v = (maxX * i) / ticks;
    add(
      "text",
      { x: X(v), y: B + 23, "text-anchor": "middle" },
      Math.round(v) + (i === ticks ? (timed ? " s" : " " + t("轮")) : ""),
    );
  }
  const path = values.map((p, i) => (i ? "L" : "M") + x(p) + " " + Y(p[1])).join(" ");
  add("path", { d: path + "V" + B + "H" + x(values[0]) + "Z", fill: "url(#area)" });
  add("path", {
    d: path,
    stroke: "#185bd9",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "stroke-width": 2.5,
    fill: "none",
  });
  if (values.length < 18)
    for (const p of values) add("circle", { cx: x(p), cy: Y(p[1]), r: 3, fill: "#185bd9" });
  const xp = X(timed ? best.wall_seconds : task.iteration);
  const selected = values.findIndex((p) => p[0] === task.iteration);
  add("line", { x1: xp, x2: xp, y1: T, y2: B, stroke: "#185bd9", "stroke-dasharray": "4 4" });
  if (selected >= 0)
    add("circle", {
      cx: xp,
      cy: Y(values[selected][1]),
      r: 6,
      fill: "#185bd9",
      stroke: "#c6deff",
      "stroke-width": 3,
    });
  const pointer = add("circle", { r: 5, fill: "#185bd9", stroke: "white", "stroke-width": 2 });
  function hover(i) {
    const p = values[i],
      current = i === selected;
    const px = current ? xp : x(p),
      py = Y(p[1]);
    const time = (current ? best.wall_seconds : p[2]).toFixed(2) + " " + t("秒");
    const step = language === "en" ? "Iteration " + number(p[0]) : "第 " + number(p[0]) + " 轮";
    const value =
      (key === "return"
        ? p[1].toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })
        : measure(p[1], unit)) + unit;
    cursor.value = i;
    cursor.setAttribute(
      "aria-valuetext",
      [step, time, value].join(language === "en" ? ", " : "，"),
    );
    pointer.setAttribute("visibility", current ? "hidden" : "visible");
    pointer.setAttribute("cx", px);
    pointer.setAttribute("cy", py);
    tip.replaceChildren(
      make("b", step),
      make("b", current ? t("最佳") : ""),
      make("span", key === "return" ? t("回报") : t(labels[key])),
      make("strong", value),
      make("span", t("用时")),
      make("strong", time),
    );
    tip.hidden = false;
    const tw = tip.offsetWidth,
      th = tip.offsetHeight;
    const left = W < 400 && current ? R - tw - 5 : px - tw - 14 > L ? px - tw - 14 : px + 14;
    tip.style.left = Math.max(0, Math.min(W - tw, left)) + "px";
    tip.style.top = Math.max(T, Math.min(B - th, py > B / 2 ? py - th - 18 : py + 22)) + "px";
  }
  function pin() {
    if (selected >= 0) hover(selected);
    else {
      tip.hidden = true;
      pointer.setAttribute("visibility", "hidden");
    }
  }
  cursor.max = values.length - 1;
  Object.assign(cursor.style, {
    left: L - 7 + "px",
    top: T - 7 + "px",
    width: R - L + 14 + "px",
    height: B - T + 14 + "px",
  });
  cursor.oninput = cursor.onfocus = () => hover(+cursor.value);
  // Native range dragging assumes equal sample spacing. Use the actual log times.
  cursor.onpointerdown = (e) => {
    e.preventDefault();
    cursor.focus({ preventScroll: true });
    cursor.setPointerCapture(e.pointerId);
    cursor.onpointermove(e);
  };
  cursor.onpointermove = (e) => {
    const pos = e.clientX - plot.getBoundingClientRect().left;
    hover(
      values.reduce((a, p, i) => (Math.abs(x(p) - pos) < Math.abs(x(values[a]) - pos) ? i : a), 0),
    );
  };
  cursor.onblur = pin;
  cursor.onpointerleave = (e) => {
    if (e.pointerType === "mouse") pin();
  };
  pin();
}
el("metric").onchange = draw;
for (const btn of el("axis").children)
  btn.onclick = () => {
    timed = btn.dataset.axis === "time";
    for (const choice of el("axis").children) choice.setAttribute("aria-pressed", btn === choice);
    draw();
  };
new ResizeObserver(draw).observe(el("plot"));
function showCount() {
  const passed = data.results.filter((r) => r.passed).length;
  text("count", passed + " / " + data.catalog.length + (language === "en" ? " passed" : " 已达标"));
}

el("language").onclick = () => {
  const section = activeSection?.key;
  const expanded = !el("history-panel").hidden;
  language = language === "en" ? "zh" : "en";
  const url = new URL(location.href);
  url.searchParams.set("lang", language);
  history.replaceState(null, "", url);
  try {
    localStorage.setItem("dmcontrol.lang", language);
  } catch {
    // The URL still remembers this choice.
  }
  localizePage();
  if (loadFailed) text("message", t("训练记录暂时无法读取，请稍后刷新。"));
  if (!data) return;
  showCount();
  route(true);
  if (task) {
    playing();
    records(expanded);
    if (section && section !== "overview") jumpTo(section);
  }
};

let loadFailed = false;
async function refresh() {
  try {
    const res = await fetch("results.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("results");
    const json = await res.json();
    loadFailed = false;
    // Re-recording a task keeps the filenames, so refresh both assets when their content changes.
    for (const run of json.results) {
      run.video += `?v=${run.media_version}`;
      run.poster += `?v=${run.media_version}`;
    }
    if (JSON.stringify(json) === JSON.stringify(data) || !video.paused || preview.open) return;
    const refreshing = Boolean(data);
    data = json;
    showCount();
    route(refreshing);
  } catch (err) {
    loadFailed = true;
    console.error(err);
    text("message", t("训练记录暂时无法读取，请稍后刷新。"));
  }
}
window.addEventListener("hashchange", () => {
  if (!data) return;
  toggleMenu(false);
  el("filter").value = "";
  route();
});
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 60000);
