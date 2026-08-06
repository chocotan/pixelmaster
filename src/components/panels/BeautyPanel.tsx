import { Section, Slider } from "../controls";
import { useStore } from "../../store";

/** 人像美化功能滑杆区（皮肤 / 祛除瑕疵），对齐像素蛋糕功能区结构。 */
export default function BeautyPanel() {
  const ai = useStore((s) => s.ai);
  if (!ai || ai.faces.length === 0) return null;
  return (
    <>
      <Section title="皮肤" open>
        <Slider k="skinSmooth" label="磨皮" min={0} max={100} step={1} />
        <Slider k="skinTexture" label="纹理度" min={-100} max={100} step={1} />
        <Slider k="skinGlow" label="光泽度" min={0} max={100} step={1} />
        <Slider k="faceBright" label="面部提亮" min={0} max={100} step={1} />
        <Slider k="faceSkinUniform" label="面部肤色统一" min={0} max={100} step={1} />
        <Slider k="bodySkinUniform" label="身体肤色统一" min={0} max={100} step={1} />
        <Slider k="skinWhiten" label="美白" min={0} max={100} step={1} />
        <Slider k="skinRuddy" label="红润" min={0} max={100} step={1} />
      </Section>
      <Section title="祛除瑕疵" open>
        <Slider k="blemish" label="祛斑祛痘" min={0} max={100} step={1} />
        <Slider k="keepTexture" label="质感保留" min={0} max={100} step={1} />
        <Slider k="deoil" label="祛油光" min={0} max={100} step={1} />
        <Slider k="darkCircle" label="祛黑眼圈" min={0} max={100} step={1} />
      </Section>
      <Section title="眼睛增强">
        <Slider k="eyeBright" label="亮眼" min={0} max={100} step={1} />
        <Slider k="eyeRed" label="祛红血丝" min={0} max={100} step={1} />
      </Section>
      <Section title="牙齿美化">
        <Slider k="teethWhite" label="牙齿美白" min={0} max={100} step={1} />
      </Section>
      <Section title="面部重塑">
        <Slider k="faceSlim" label="瘦脸" min={-100} max={100} step={1} />
        <Slider k="faceSmall" label="小脸" min={-100} max={100} step={1} />
        <Slider k="vFace" label="V脸" min={-100} max={100} step={1} />
        <Slider k="chinLen" label="下巴长短" min={-100} max={100} step={1} />
        <Slider k="chinSharp" label="尖下巴" min={-100} max={100} step={1} />
        <Slider k="eyeSize" label="大眼" min={-100} max={100} step={1} />
        <Slider k="eyeDist" label="眼距" min={-100} max={100} step={1} />
        <Slider k="noseSize" label="鼻子大小" min={-100} max={100} step={1} />
        <Slider k="mouthSize" label="嘴巴大小" min={-100} max={100} step={1} />
        <Slider k="mouthWidth" label="嘴宽" min={-100} max={100} step={1} />
      </Section>
    </>
  );
}
