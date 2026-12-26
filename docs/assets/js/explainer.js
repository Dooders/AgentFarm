// Interactive figures on the "How it works" pages. Each page is readable
// without this script; it adds the controls and the moving parts.
(() => {
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  const signed = (value, digits) => (value < 0 ? "−" : "+") + Math.abs(value).toFixed(digits);

  const setPressed = (buttons, isOn) => {
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(isOn(button)));
    }
  };

  // Fill every [data-text="key"] inside root from a plain object.
  const fill = (root, values) => {
    for (const slot of root.querySelectorAll("[data-text]")) {
      const value = values[slot.dataset.text];
      if (value !== undefined && slot.textContent !== value) {
        slot.textContent = value;
      }
    }
  };

  const reveal = (root, isLive = true) => {
    root.classList.toggle("is-live", isLive);
    for (const element of root.querySelectorAll("[data-needs-script]")) {
      element.toggleAttribute("hidden", !isLive);
    }
  };

  // --- The map: one recorded run at four zoom levels -----------------------
  const startMap = async (root) => {
    const world = root.querySelector("[data-world]");
    const caption = root.querySelector("[data-caption]");
    const playButton = root.querySelector("[data-play]");
    const scrubber = root.querySelector("[data-scrub]");
    const stepLabel = root.querySelector("[data-step]");
    const zoomButtons = root.querySelectorAll("[data-zoom]");
    const draw = (name, path) => world.querySelector(`[data-draw="${name}"]`).setAttribute("d", path);

    let run;
    reveal(root);
    try {
      const response = await fetch(root.dataset.src);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      run = await response.json();
    } catch (error) {
      reveal(root, false);
      caption.textContent = "The recorded run didn’t load. Reload the page to try again.";
      return;
    }

    const lastFrame = run.frames.length - 1;
    const lastInCredit = 325;
    const births = [33, 39, 73, 84];
    const words = ["no", "one", "two", "three", "four"];
    let scale = 0;
    let index = Number(scrubber.value);
    let box = null;
    let timer = null;
    let glide = null;
    scrubber.max = String(lastFrame);

    const dots = (points, radius) => {
      let path = "";
      for (let n = 0; n < points.length; n += 2) {
        path += `M${points[n] - radius} ${points[n + 1]}a${radius} ${radius} 0 1 0 ${2 * radius} 0a${radius} ${radius} 0 1 0 ${-2 * radius} 0Z`;
      }
      return path;
    };

    const viewFor = (atScale, atIndex) => {
      const [x, y] = run.frames[atIndex].h;
      if (atScale === 0) {
        return [x - 6.5, y - 6.5, 13, 13];
      }
      return atScale === 1 ? [0.5, 0.5, 22, 22] : [-0.75, -0.75, 51.5, 51.5];
    };

    const describe = (frame) => {
      const food = Math.max(0, frame.h[2]);
      const born = births.filter((step) => step <= frame.t).length;
      const living = frame.k.length / 2;
      const ground = frame.r.reduce((total, amount) => total + amount, 0);
      if (scale === 0) {
        const state = food > 0
          ? `This agent is carrying ${food.toFixed(1)} food and spends a little every step.`
          : "This agent has run out of food, and a hunger count is running.";
        return `${state} It can sense only the 13 by 13 cells in this frame.`;
      }
      if (scale === 1) {
        if (frame.t > lastInCredit) {
          return "Its food balance became negative at step 326. Later food gains never made it positive again, and it starves at step 425 after 100 steps with a depleted balance.";
        }
        const rest = frame.t < 100
          ? "It found a rich patch in its first ten steps and lived off that store for a long time."
          : "The first patch is spent, so it drifts away and lives on scraps.";
        return `The black line is everywhere it has been. ${rest}`;
      }
      if (scale === 2) {
        if (born === 0) {
          return "No children yet. The first arrives at step 33.";
        }
        const had = `It has had ${words[born]} ${born === 1 ? "child" : "children"}`;
        if (living === born) {
          return `${had}, still living.`;
        }
        return living
          ? `${had}, and ${words[living]} of them ${living === 1 ? "is" : "are"} still alive.`
          : `${had}, and has outlived them all.`;
      }
      const story = frame.t < 60
        ? "The first food is going fast, and births outrun deaths."
        : frame.t < 130
          ? "The food is nearly gone, but the crowd it raised is still here."
          : frame.t < 340
            ? "So little food grows back that the population is falling."
            : "The population has fallen back to about the thirty it began with.";
      return `${frame.n} agents are alive, and ${ground} food is left in the ground. ${story}`;
    };

    const render = () => {
      const frame = run.frames[index];
      const small = scale === 0 ? 0.36 : 0.44;
      const focus = frame.h.slice(0, 2);
      world.setAttribute("viewBox", (box || viewFor(scale, index)).join(" "));

      let food = "";
      frame.r.forEach((amount, n) => {
        if (amount > 0) {
          const side = 0.5 + 1.5 * Math.sqrt(amount / 30);
          const [x, y] = run.patches[n];
          food += `M${x - side / 2} ${y - side / 2}h${side}v${side}h${-side}Z`;
        }
      });
      draw("food", food);

      // Children get their own mark in the family view. Elsewhere they are part of the crowd.
      const crowd = scale === 2 ? frame.o : frame.o.concat(frame.k);
      draw("others", dots(crowd, small));
      world.querySelector('[data-draw="others"]').setAttribute("opacity", [1, 0.22, 0.16, 1][scale]);
      draw("followed", dots(focus, [0.42, 0.5, 0.75, 0.75][scale]));
      draw("trail", scale === 1
        ? run.frames.slice(0, index + 1).map((past, n) => `${n ? "L" : "M"}${past.h[0]} ${past.h[1]}`).join("")
        : "");
      draw("children", scale === 2 ? dots(frame.k, 0.75) : "");
      let kin = "";
      if (scale === 2) {
        for (let n = 0; n < frame.k.length; n += 2) {
          kin += `M${focus[0]} ${focus[1]}L${frame.k[n]} ${frame.k[n + 1]}`;
        }
      }
      draw("kin", kin);

      const text = describe(frame);
      caption.textContent = text;
      stepLabel.textContent = `Step ${frame.t}`;
      scrubber.value = String(index);
      scrubber.setAttribute("aria-valuetext", `Step ${frame.t}`);
      world.setAttribute("aria-label", `Step ${frame.t} of a recorded run. ${text}`);
      setPressed(zoomButtons, (button) => Number(button.dataset.zoom) === scale);
      for (const group of root.querySelectorAll("[data-group]")) {
        group.classList.toggle("is-on", Number(group.dataset.group) === scale);
      }
    };

    const zoomTo = (next) => {
      const from = box || viewFor(scale, index);
      const to = viewFor(next, index);
      window.cancelAnimationFrame(glide);
      scale = next;
      if (still.matches || timer) {
        box = null;
        render();
        return;
      }
      const began = performance.now();
      const move = (now) => {
        const part = Math.min(1, Math.max(0, (now - began) / 450));
        const eased = 1 - Math.pow(1 - part, 3);
        box = part < 1 ? from.map((value, n) => value + (to[n] - value) * eased) : null;
        render();
        if (part < 1) {
          glide = window.requestAnimationFrame(move);
        }
      };
      box = from;
      render();
      glide = window.requestAnimationFrame(move);
    };

    const stop = () => {
      window.clearInterval(timer);
      timer = null;
      playButton.textContent = "Play";
    };

    const settle = () => {
      window.cancelAnimationFrame(glide);
      box = null;
    };

    playButton.addEventListener("click", () => {
      if (timer) {
        stop();
        return;
      }
      settle();
      index = index >= lastFrame ? 0 : index;
      playButton.textContent = "Pause";
      timer = window.setInterval(() => {
        if (index >= lastFrame) {
          stop();
          return;
        }
        index += 1;
        render();
      }, 220);
      render();
    });
    scrubber.addEventListener("input", () => {
      stop();
      settle();
      index = Number(scrubber.value);
      render();
    });
    for (const button of zoomButtons) {
      button.addEventListener("click", () => zoomTo(Number(button.dataset.zoom)));
    }

    let grid = "";
    for (let n = 0; n <= 51; n += 1) {
      grid += `M${n - 0.5} -0.5V50.5M-0.5 ${n - 0.5}H50.5`;
    }
    draw("grid", grid);
    render();
  };

  // --- The parts of an agent ------------------------------------------------
  const startParts = (root) => {
    const buttons = root.querySelectorAll("[data-part]");
    const texts = root.querySelectorAll("[data-part-text]");
    const show = (name) => {
      setPressed(buttons, (button) => button.dataset.part === name);
      for (const text of texts) {
        text.hidden = text.dataset.partText !== name;
      }
    };
    for (const button of buttons) {
      button.addEventListener("click", () => show(button.dataset.part));
    }
    reveal(root);
    show("brain");
  };

  // Share of choices made at random at a given age, from today's defaults.
  const randomShare = (age) => Math.max(0.01, Math.pow(0.995, age));

  // --- The learning loop ----------------------------------------------------
  const startLoop = (root) => {
    const script = [
      ["Gather", 3], ["Move", 0], ["Defend", 0], ["Gather", 3], ["Move", 0], ["Pass", 0], ["Move", 0],
      ["Gather", 0], ["Defend", 0], ["Gather", 3], ["Communicate", 0], ["Move", 0], ["Pass", 0],
    ];
    const batch = 32;
    const every = 4;
    const stageButtons = root.querySelectorAll("[data-stage]");
    const panels = root.querySelectorAll("[data-panel]");
    const nextButton = root.querySelector("[data-next]");
    const wall = root.querySelector("[data-wall]");
    const arc = root.querySelector("[data-arc]");
    const bestBar = root.querySelector("[data-width]");
    const squares = Array.from({ length: batch }, () => wall.appendChild(document.createElement("span")));
    let step = 25;
    let stage = 0;
    let timer = null;

    const momentAt = (n) => {
      const [action, gained] = script[(n - 1) % script.length];
      const change = gained - 0.15;
      const did = action === "Pass" ? 0 : 0.05;
      const roll = Math.sin(n * 12.9898) * 43758.5453;
      return {
        action,
        gained,
        change,
        did,
        score: change * 0.1 + 0.1 + did,
        random: roll - Math.floor(roll) < randomShare(n - 1),
      };
    };

    const render = () => {
      const now = momentAt(step);
      const kept = stage >= 4 ? step : step - 1;
      const sessions = kept < batch ? 0 : Math.floor((kept - batch) / every) + 1;
      const practicing = kept >= batch && kept % every === 0;
      const best = Math.round((1 - randomShare(step - 1)) * 100);

      setPressed(stageButtons, (button) => Number(button.dataset.stage) === stage);
      for (const panel of panels) {
        panel.hidden = Number(panel.dataset.panel) !== stage;
      }
      nextButton.textContent = stage === 5 ? "Next step" : "Next";
      bestBar.style.width = `${best}%`;
      arc.setAttribute("stroke-dasharray", `${(Math.min(1, kept / batch) * 345.6).toFixed(1)} 400`);

      const first = Math.max(0, kept - batch);
      squares.forEach((square, n) => {
        const id = first + n + 1;
        const score = id > kept ? null : momentAt(id).score;
        square.className = score === null ? "" : score > 0.3 ? "is-high" : score > 0.1 ? "is-mid" : "is-low";
      });
      wall.setAttribute("aria-label", `${kept} memories stored`);

      fill(root, {
        step: `Step ${step}`,
        action: now.action,
        random: `${100 - best}%`,
        best: `${best}%`,
        how: now.random ? "Picked at random this time." : "Its own best guess this time.",
        acts: now.gained
          ? "It gathers from the patch. Living also costs a little food, as it does on every step."
          : "It does that one thing, and the step costs it a little food.",
        effect: `Food ${signed(now.change, 2)}, ${now.gained ? "from 3 gathered and 0.15 spent" : "the cost of one step"}`,
        food: signed(now.change, 2),
        foodScore: signed(now.change * 0.1, 3),
        did: now.did ? "+0.050" : "0.000",
        score: signed(now.score, 3),
        drill: kept < batch ? "Not yet" : practicing ? "Practicing now" : "Not on this step",
        drillNote: kept < batch
          ? `It has ${kept} of the ${batch} memories it needs to begin.`
          : `It has practiced ${sessions} ${sessions === 1 ? "time" : "times"} in its life.`,
        wallNote: kept <= batch
          ? "Each square is one step. The stronger the gold, the higher its score."
          : `The latest ${batch} of ${kept}. The stronger the gold, the higher its score.`,
      });
    };

    const halt = () => {
      window.clearInterval(timer);
      timer = null;
    };

    for (const button of stageButtons) {
      button.addEventListener("click", () => {
        halt();
        stage = Number(button.dataset.stage);
        render();
      });
    }
    nextButton.addEventListener("click", () => {
      halt();
      if (stage < 5) {
        stage += 1;
      } else {
        step += 1;
        stage = 0;
      }
      render();
    });
    root.querySelector("[data-run]").addEventListener("click", () => {
      halt();
      stage = 5;
      if (still.matches) {
        step += 10;
        render();
        return;
      }
      let left = 10;
      timer = window.setInterval(() => {
        step += 1;
        left -= 1;
        if (left === 0) {
          halt();
        }
        render();
      }, 140);
      render();
    });

    reveal(root);
    render();
  };

  // --- From guessing to choosing --------------------------------------------
  const startTrust = (root) => {
    const slider = root.querySelector("[data-age]");
    const marker = root.querySelector("[data-now]");
    const picks = root.querySelector("[data-picks]");
    const squares = Array.from({ length: 100 }, () => picks.appendChild(document.createElement("span")));

    const render = () => {
      const age = Number(slider.value);
      const share = randomShare(age);
      const random = Math.round(share * 100);
      marker.style.left = `${age / 10}%`;
      marker.style.top = `${(1 - share) * 100}%`;
      squares.forEach((square, n) => square.classList.toggle("is-random", n < random));
      fill(root, {
        age: age.toLocaleString("en-US"),
        picks: `Out of 100 choices at age ${age.toLocaleString("en-US")}, ${random} ${random === 1 ? "is" : "are"} random`,
      });
    };

    slider.addEventListener("input", render);
    reveal(root);
    render();
  };

  const start = (selector, begin) => document.querySelectorAll(selector).forEach(begin);
  start("[data-map]", startMap);
  start("[data-parts]", startParts);
  start("[data-loop]", startLoop);
  start("[data-trust]", startTrust);
})();
