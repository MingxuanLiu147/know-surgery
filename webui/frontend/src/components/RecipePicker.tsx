import type { Recipe } from "../types";
import { useI18n } from "../i18n";

export function methodName(trainer: string): string {
  return (trainer.split("/").at(-1) || trainer).replace(/_?official$/i, "");
}

export function datasetName(datasets: Record<string, string>): string {
  return [...new Set(Object.values(datasets).map(id => id
    .replace(/_workbench.*$/, "").replace(/_(train|QA|edit|inject|forget|retain).*$/, "")))].join(" + ");
}

/** Select only registered combinations; each change retains a complete recipe. */
export function RecipePicker({ recipes, value, onChange, onCustomize }: {
  recipes: Recipe[];
  value: string;
  onChange: (recipe: Recipe) => void;
  onCustomize: () => void;
}) {
  const { language, t } = useI18n();
  const current = recipes.find(recipe => recipe.id === value);
  if (!current) return null;
  const models = [...new Set(recipes.map(recipe => recipe.model))];
  const modelRecipes = recipes.filter(recipe => recipe.model === current.model);
  const methods = [...new Set(modelRecipes.map(recipe => recipe.trainer))];
  const choices = modelRecipes.filter(recipe => recipe.trainer === current.trainer);
  const choose = (candidates: Recipe[]) => {
    const match = candidates.find(recipe => JSON.stringify(recipe.datasets) === JSON.stringify(current.datasets))
      || candidates[0];
    if (match) onChange(match);
  };
  return <div className="recipe-picker">
    <div className="recipe-selector-grid">
      <label className="field">
        <span>{t("model")}</span>
        <select value={current.model} onChange={event => {
          const candidates = recipes.filter(recipe => recipe.model === event.target.value);
          choose(candidates.filter(recipe => recipe.trainer === current.trainer).length
            ? candidates.filter(recipe => recipe.trainer === current.trainer) : candidates);
        }}>
          {models.map(model => <option key={model} value={model}>{model}</option>)}
        </select>
      </label>
      <label className="field">
        <span>{t("method")}</span>
        <select value={current.trainer} onChange={event => choose(modelRecipes.filter(recipe => recipe.trainer === event.target.value))}>
          {methods.map(method => <option key={method} value={method}>{methodName(method)}</option>)}
        </select>
      </label>
      <label className="field field-wide">
        <span>{language === "zh" ? "数据与配方" : "Dataset and recipe"}</span>
        <select value={current.id} onChange={event => {
          const recipe = choices.find(item => item.id === event.target.value);
          if (recipe) onChange(recipe);
        }}>
          {choices.map(recipe => <option key={recipe.id} value={recipe.id}>
            {datasetName(recipe.datasets)}{recipe.id.endsWith("-workbench") && recipe.id.includes("llama32-1b")
              ? (language === "zh" ? " · 50 条知识" : " · 50 knowledge records")
              : choices.filter(item => datasetName(item.datasets) === datasetName(recipe.datasets)).length > 1 ? ` · ${recipe.experiment}` : ""}
          </option>)}
        </select>
      </label>
    </div>
    <div className="recipe-picker-foot">
      <span>{language === "zh" ? "按已注册配方联动选择，参数可在运行前调整。" : "Selections follow registered recipes. Review parameters before running."}</span>
      <button type="button" className="text-action" onClick={onCustomize}>
        {language === "zh" ? "自定义组合" : "Customize"}
      </button>
    </div>
  </div>;
}
