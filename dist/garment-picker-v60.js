const categoryNames = {
  tshirt: "短袖 T 恤", long_sleeve_tee: "长袖 T 恤", shirt_blouse: "衬衫", polo: "Polo 衫",
  hoodie_sweatshirt: "卫衣", knitwear: "针织衫", jacket_coat: "外套",
  tank_top: "背心", dress_upper: "连衣裙上半身", upload: "已上传",
};

export async function mountGarmentPicker(container, {port, onSelect, onStatus, onPending}) {
  const api = new URL(`http://127.0.0.1:${port}/`);
  const categories = document.createElement("select");
  categories.setAttribute("aria-label", "样衣类别");
  const grid = document.createElement("div");
  grid.className = "garment-grid";
  const pages = document.createElement("div");
  pages.className = "garment-pages";
  const upload = document.createElement("input");
  upload.type = "file";
  upload.accept = "image/png,image/jpeg";
  upload.id = "garment-upload";
  const uploadLabel = document.createElement("label");
  uploadLabel.htmlFor = upload.id;
  uploadLabel.textContent = "上传样衣";
  const uploadBar = document.createElement("div");
  uploadBar.className = "garment-upload";
  uploadBar.append(uploadLabel, upload);
  container.replaceChildren(categories, grid, pages, uploadBar);
  let garments = [];
  let selected = null;
  let revision = 0;
  let page = 0;
  const perPage = 12;

  async function request(path, options) {
    const response = await fetch(new URL(path, api), options);
    if (!response.ok) {
      const info = await response.json().catch(() => ({}));
      throw new Error(typeof info.detail === "string" ? info.detail : "样衣请求失败");
    }
    return response.json();
  }

  async function selectGarment(id) {
    const token = ++revision;
    onPending?.();
    onStatus("正在切换样衣");
    try {
      const result = await request("garment/select", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({garment_id: id}),
      });
      if (revision !== token) return;
      selected = result.garment_id;
      render();
      onSelect(selected);
    } catch (error) {
      if (revision !== token) return;
      onStatus(error.message);
      onSelect(selected);
    }
  }

  function render() {
    const items = garments.filter(item => categories.value === "" || item.category === categories.value);
    page = Math.min(page, Math.max(0, Math.ceil(items.length / perPage) - 1));
    grid.replaceChildren(...items.slice(page * perPage, (page + 1) * perPage).map(item => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "garment-swatch";
      button.setAttribute("aria-pressed", String(selected === item.garment_id));
      button.setAttribute("aria-label", categoryNames[item.category] || "样衣");
      const img = document.createElement("img");
      img.alt = "";
      img.loading = "lazy";
      img.src = new URL(`garments/${item.garment_id}`, api);
      button.append(img);
      button.addEventListener("click", () => selectGarment(item.garment_id));
      return button;
    }));
    const prev = document.createElement("button");
    const next = document.createElement("button");
    prev.type = next.type = "button";
    prev.textContent = "上一页";
    next.textContent = "下一页";
    prev.disabled = page === 0;
    next.disabled = (page + 1) * perPage >= items.length;
    prev.addEventListener("click", () => { page--; render(); });
    next.addEventListener("click", () => { page++; render(); });
    pages.replaceChildren(prev, next);
  }

  async function refresh() {
    garments = await request("garments");
    const active = categories.value;
    const discovered = [...new Set(garments.map(garment => garment.category))];
    categories.replaceChildren(new Option("全部类别", ""), ...discovered.map(key =>
      new Option(categoryNames[key] || key, key)));
    categories.value = discovered.includes(active) ? active : "";
    render();
  }

  categories.addEventListener("change", () => { page = 0; render(); });
  upload.addEventListener("change", async () => {
    const file = upload.files[0];
    if (!file) return;
    const token = ++revision;
    upload.disabled = true;
    onPending?.();
    onStatus("正在生成透明背景");
    try {
      const result = await request("garments", {method: "POST", headers: {"Content-Type": file.type}, body: file});
      if (revision !== token) return;
      selected = result.garment_id;
      onSelect(selected);
    } catch (error) {
      if (revision === token) {
        onStatus(error.message);
        onSelect(selected);
      }
      return;
    } finally {
      upload.disabled = false;
      upload.value = "";
    }
    try {
      await refresh();
      if (revision !== token) return;
      categories.value = "upload";
      page = 0;
      render();
    } catch (error) {
      if (revision === token) onStatus(error.message);
    }
  });
  await refresh();
}
