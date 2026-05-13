# lesinhcong.github.io
using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.Data;
using System.IO;

namespace CarEvaluationML
{
    // 1. Định nghĩa cấu trúc dữ liệu đầu vào (tương ứng với các cột trong file CSV)
    public class CarData
    {
        [LoadColumn(0)] public string Buying { get; set; }
        [LoadColumn(1)] public string Maint { get; set; }
        [LoadColumn(2)] public string Doors { get; set; }
        [LoadColumn(3)] public string Persons { get; set; }
        [LoadColumn(4)] public string LugBoot { get; set; }
        [LoadColumn(5)] public string Safety { get; set; }
        [LoadColumn(6)] public string Label { get; set; } // Cột kết quả phân loại (Target)
    }

    // 2. Định nghĩa cấu trúc kết quả dự đoán của mô hình
    public class CarPrediction
    {
        [ColumnName("PredictedLabel")]
        public string PredictedClass { get; set; } // Kết quả dự đoán: unacc, acc, good, vgood

        public float[] Score { get; set; } // Xác suất của từng lớp
    }

    class Program
    {
        static void Main(string[] sender)
        {
            // ĐƯỜNG DẪN ĐẾN FILE DỮ LIỆU CỦA BẠN (Hãy sửa lại cho đúng đường dẫn máy bạn)
            string dataPath = @"D:\car.csv";

            if (!File.Exists(dataPath))
            {
                Console.WriteLine($"Khong tim thay file du lieu tai: {dataPath}. Vui long kiem tra lai!");
                return;
            }

            // Khởi tạo ML Context (Tương tự như môi trường làm việc chính của ML.NET)
            MLContext mlContext = new MLContext(seed: 42);

            Console.WriteLine("--- Dang doc du lieu va phan tach tap Train/Test ---");

            // Đọc dữ liệu từ file CSV (Dữ liệu phân tách bằng dấu phẩy, không có dòng tiêu đề)
            IDataView dataView = mlContext.Data.LoadFromTextFile<CarData>(dataPath, separatorChar: ',', hasHeader: false);

            // Chia dữ liệu: 80% để học (Train), 20% để kiểm tra (Test)
            var trainTestData = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 42);
            var trainData = trainTestData.TrainSet;
            var testData = trainTestData.TestSet;

            Console.WriteLine("--- Dang thiet lap Pipeline va Ma hoa du lieu (Pipeline) ---");

            // Trong C#, ta dùng kỹ thuật Pipeline để tự động mã hóa Text thành Số (FeaturizeText)
            // Cây quyết định trong ML.NET phân loại đa lớp sử dụng thuật toán FastTree (LightGBM bản đa lớp)
            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label") // Chuyển nhãn chữ sang dạng Key số
                .Append(mlContext.Transforms.FeaturizeText("BuyingFeat", nameof(CarData.Buying)))
                .Append(mlContext.Transforms.FeaturizeText("MaintFeat", nameof(CarData.Maint)))
                .Append(mlContext.Transforms.FeaturizeText("DoorsFeat", nameof(CarData.Doors)))
                .Append(mlContext.Transforms.FeaturizeText("PersonsFeat", nameof(CarData.Persons)))
                .Append(mlContext.Transforms.FeaturizeText("LugBootFeat", nameof(CarData.LugBoot)))
                .Append(mlContext.Transforms.FeaturizeText("SafetyFeat", nameof(CarData.Safety)))
                // Gộp tất cả các đặc trưng lại thành 1 cột duy nhất tên là "Features"
                .Append(mlContext.Transforms.Concatenate("Features",
                    "BuyingFeat", "MaintFeat", "DoorsFeat", "PersonsFeat", "LugBootFeat", "SafetyFeat"))
                // Thêm thuật toán Cây quyết định (Cụ thể là GBDT/FastTree trong ML.NET)
                .Append(mlContext.MulticlassClassification.Trainers.OneVersusAll(mlContext.BinaryClassification.Trainers.FastTree()))
                // Chuyển kết quả dự đoán dạng Key số quay ngược lại thành Nhãn chữ ban đầu để dễ đọc
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            Console.WriteLine("--- Dang Huan luyen mo hinh Cay quyet dinh (Train Model) ---");
            var model = pipeline.Fit(trainData);

            Console.WriteLine("--- Dang danh gia mo hinh tren tap kiem thu (Evaluate Model) ---");
            var predictions = model.Transform(testData);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions);

            // In kết quả đánh giá độ chính xác toàn cục
            Console.WriteLine("\n=========================================");
            Console.WriteLine($"Do chinh xac toan cuc (Macro Accuracy): {metrics.MacroAccuracy * 100:F2}%");
            Console.WriteLine($"Do chinh xac theo trong so (Micro Accuracy): {metrics.MicroAccuracy * 100:F2}%");
            Console.WriteLine("=========================================\n");

            // --- THỬ NGHIỆM DỰ ĐOÁN MỘT CHIẾC XE MỚI ---
            Console.WriteLine("--- Thu nghiem du doan voi mot chiec xe cu the ---");
            var predictionEngine = mlContext.Model.CreatePredictionEngine<CarData, CarPrediction>(model);

            // Tạo thử 1 chiếc xe có: Giá mua rẻ, bảo dưỡng rẻ, 4 cửa, chở 4 người, cốp to, an toàn cao
            CarData sampleCar = new CarData()
            {
                Buying = "low",
                Maint = "low",
                Doors = "4",
                Persons = "4",
                LugBoot = "big",
                Safety = "high"
            };

            var result = predictionEngine.Predict(sampleCar);

            Console.WriteLine($"Thong so xe: Gia={sampleCar.Buying}, Bao duong={sampleCar.Maint}, Cua={sampleCar.Doors}, Suc chau={sampleCar.Persons}, Cop={sampleCar.LugBoot}, An toan={sampleCar.Safety}");
            Console.WriteLine($"=> KET QUA DU DOAN: Chiec xe nay thuoc loai [{result.PredictedClass.ToUpper()}]");

            Console.ReadLine(); // Giữ màn hình Console không bị tắt
        }
    }
}
